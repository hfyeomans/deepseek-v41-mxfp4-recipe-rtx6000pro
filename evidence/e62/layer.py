"""E62: replay the two KT outputs touched by layer 3. No server or model writes."""
import json
import os
from pathlib import Path
import runpy
from statistics import median

import torch

from evidence.e56.replay import calibration
from ownership import check_affinity, compare, inputs, workers
from packed_engram import SNAPSHOT


def placement(count):
    prior, perm, _ = calibration()
    cold = perm[3, 219:]
    order = sorted(range(len(cold)), key=lambda i: -prior[3, cold[i]])[:count]
    # KT's -1 sentinel also indexes the final entry in each lookup.
    local = torch.arange(166)
    remote = torch.full_like(local, -1)
    local[order] = local[-1] = -1
    remote[order] = torch.arange(count)
    return cold[order].tolist(), local, remote


def load(root):
    from kt_kernel import KTMoEWrapper
    from sglang.srt.layers.moe.kt_runtime import KtRuntime
    from sglang.srt.layers.moe.kt_remap import ExpertRemap

    runtime = KtRuntime(tp_rank=0)
    remap = ExpertRemap.from_file('config/expert-map-el8-mix-219.json', 384, 219)
    layers = []
    for i in (2, 3, 4):
        wrapper = KTMoEWrapper(
            layer_idx=i, num_experts=165, num_experts_per_tok=6, hidden_size=5120,
            moe_intermediate_size=2304, gpu_experts_mask=None, cpuinfer_threads=16,
            threadpool_count=1, weight_path=str(root), chunked_prefill_size=8192,
            method='MXFP4', max_deferred_experts_per_token=4, swiglu_limit=10.,
        )
        if not layers:
            for tid, ordinal in workers().items():
                os.sched_setaffinity(tid, {ordinal})
        runtime.load_cpu_experts(wrapper, torch.arange(165), torch.arange(384) < 219,
                                 remap.cpu_checkpoint_ids(i))
        layers.append(wrapper)
    check_affinity(range(16))
    return layers


def replay(width, layers, tensors, fused, local, remote):
    x, weights, ids, expected = inputs(width, 0, 165)
    # D4: previous deferred + current immediate; current deferred + next immediate.
    data = [v[:, 2:5].contiguous() for v in (x, weights, ids)]
    reference = expected[:, 3:5].contiguous()
    assert data[2].min() >= -1 and data[2].max() < 165
    slots = data[2][:, 1]
    moves = remote[slots] >= 0
    peer_kt = slots.masked_fill(~moves, -1)
    assert torch.equal(torch.where(local[slots] >= 0, local[slots], peer_kt), slots)
    active = moves.any(-1)
    assert active.any() and not active.all()
    host = [torch.empty_like(v[0], pin_memory=True) for v in data]
    hx, hw, hi = host
    out = torch.empty_like(reference[0], pin_memory=True)
    branch = torch.empty_like(out, pin_memory=True)
    bsz = torch.tensor([width], dtype=torch.int32, pin_memory=True)
    pool = layers[0].cpu_infer
    cpu_peer = torch.empty_like(hi[1], pin_memory=True)
    gpu = [torch.empty_like(t, device='cuda:0') for t in host]
    gx, gw, gi = gpu
    result = torch.empty_like(out, device='cuda:0')
    partial = torch.empty_like(result)
    cpu_map, gpu_map = local.cuda(), remote.cuda()
    owner, peer = torch.cuda.Stream(0), torch.cuda.Stream(1)
    px, pw, pi = [torch.empty_like(v[1], device='cuda:1') for v in gpu]

    def job(i, slots, buf, add):
        return layers[i].moe.forward_task(bsz.data_ptr(), 6, slots.data_ptr(), hw[i].data_ptr(),
                                          hx[i].data_ptr(), buf.data_ptr(), add)

    before = job(0, hi[0, 1], out[0], False)
    now = job(1, hi[1, 0], out[0], True)
    later = job(1, hi[1, 1], out[1], False)
    after = job(2, hi[2, 0], out[1], True)
    extra = [job(1, cpu_peer[i], branch[i], False) for i in range(2)]

    def run(mode):
        stream = owner.cuda_stream
        # The two surrounding jobs are identical across arms. Neither can be
        # dropped just because the middle layer has no current CPU routes.
        pool.submit_with_cuda_stream(stream, before)
        hx[1].copy_(gx[1], non_blocking=True)
        hw[1].copy_(gw[1], non_blocking=True)
        hi[1].copy_(gi[1] if mode == 'stock' else cpu_map[gi[1]], non_blocking=True)
        pool.submit_with_cuda_stream(stream, now)
        pool.submit_with_cuda_stream(stream, later)
        if mode == 'peer':
            # Join the worker stream to this capture before PyTorch's first
            # cross-device copy records a dependency on the destination.
            peer.wait_stream(owner)
            px.copy_(gx[1], non_blocking=True)
            pw.copy_(gw[1], non_blocking=True)
            pi.copy_(gpu_map[gi[1]], non_blocking=True)
            with torch.cuda.device(1):
                y = fused(px.repeat(2, 1), pi.flatten(0, 1), pw.repeat(2, 1), *tensors, 10., 1, 0)
                partial.copy_(y.view_as(partial), non_blocking=True)
            owner.wait_stream(peer)
        elif mode == 'split_cpu':
            for task in extra:
                pool.submit_with_cuda_stream(stream, task)
        pool.sync_with_cuda_stream(stream, 1 if mode != 'split_cpu' else 0)
        result[0].copy_(out[0], non_blocking=True)
        if mode == 'split_cpu':
            partial.copy_(branch, non_blocking=True)
        if mode in ('split_cpu', 'peer'):
            result[0].add_(partial[0])
        pool.submit_with_cuda_stream(stream, after)
        pool.sync_with_cuda_stream(stream, 0)
        result[1].copy_(out[1], non_blocking=True)
        if mode in ('split_cpu', 'peer'):
            result[1].add_(partial[1])

    def stage(n):
        for src, h, g in zip(data, host, gpu):
            h.copy_(src[n])
            g.copy_(h)
        cpu_peer.copy_(peer_kt[n])

    modes = ('stock', 'omit', 'split_cpu', 'peer')
    graphs = {}
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    with torch.cuda.stream(peer), torch.cuda.stream(owner):
        stage(0)
        for mode in modes:
            run(mode)
            owner.synchronize()
            peer.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            run(mode)
            graph.capture_end()
            graphs[mode] = graph
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        outputs = torch.empty_like(reference, device='cuda:0')
        baseline = {}
        timings = {m: [] for m in modes}
        for repeat in range(7):
            for mode in (modes if repeat % 2 else reversed(modes)):
                times = []
                for n in range(len(reference)):
                    stage(n)
                    begin.record()
                    graphs[mode].replay()
                    end.record()
                    end.synchronize()
                    times.append(begin.elapsed_time(end) * 1000)
                    outputs[n].copy_(result)
                got = outputs.cpu()
                assert torch.isfinite(got).all()
                assert torch.equal(got[~active], reference[~active]), mode
                if mode == 'stock':
                    assert torch.equal(got, reference), compare(got, reference)
                if repeat:
                    assert torch.equal(got, baseline[mode]), (mode, 'unstable')
                    timings[mode].append(times)
                else:
                    baseline[mode] = got
                    print(width, mode, compare(got, reference), flush=True)
    assert not torch.equal(baseline['omit'], reference)
    assert torch.equal((baseline['omit'] != reference).any(-1), active)
    for mode in modes:
        us = list(map(median, zip(*timings[mode])))
        stats = dict(width=width, mode=mode, steps=len(us), median_us=median(us),
                     active_rows=active.sum((0, 2)).tolist(), worker_routes=moves.sum((0, 2, 3)).tolist(),
                     changed_rows=(baseline[mode] != reference).any(-1).sum((0, 2)).tolist(),
                     parity=compare(baseline[mode], reference), step_us=us)
        if mode == 'peer':
            stats['vs_split_cpu'] = compare(baseline[mode], baseline['split_cpu'])
            assert not ((baseline[mode] == baseline['omit']).all(-1) & active).any()
        print('E62', json.dumps(stats, allow_nan=False), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 2
    assert all(torch.cuda.can_device_access_peer(i, 1-i) for i in (0, 1))
    root = Path('/model/snapshots') / SNAPSHOT
    layers = load(root)
    print('submit affinity', sorted(os.sched_getaffinity(0)), flush=True)
    loader = runpy.run_path('scripts/kt-export-bench.py')
    ids, local, remote = placement(100)
    with torch.cuda.device(1):
        tensors = loader['resident_layout'](loader['Snapshot'](root), 3, ids, 0, 1, 2304, 'cuda')
        assert sum(t.nbytes for t in tensors) == 100 * 18_800_640
    for width in (1, 4):
        replay(width, layers, tensors, loader['run_sm120_mxfp4_moe'], local, remote)
    check_affinity(range(16))
