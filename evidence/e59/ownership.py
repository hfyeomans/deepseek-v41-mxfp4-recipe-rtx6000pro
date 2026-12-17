"""E59b: replay rank-0 dumps with the original pool or disjoint CCDs on x86-64."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch
from handoffs import samples


def partition(ids, weights, final, lo, hi):
    local = ids.long() - 219 - lo
    local.masked_fill_((local < 0) | (local >= hi - lo), -1)
    if final:
        return (local,)
    top = weights.topk(3, dim=1)
    assert (top.values[:, 1] > top.values[:, 2]).all()
    now = torch.isin(ids, ids.gather(1, top.indices[:, :2]))
    return local.masked_fill(~now, -1), local.masked_fill(now, -1)


def workers():
    return {int(t.name): int(name.split('_')[-1]) for t in Path('/proc/self/task').iterdir()
            if (name := (t / 'comm').read_text()).startswith('numa_0_')}


def load(lo, hi, cores):
    from kt_kernel import KTMoEWrapper
    from sglang.srt.layers.moe.kt_runtime import KtRuntime
    from sglang.srt.layers.moe.kt_remap import ExpertRemap

    rt = KtRuntime(tp_rank=0)
    remap = ExpertRemap.from_file('/config/expert-map-el8-mix-219.json', 384, 219)
    mask = torch.arange(384) < 384 - (hi - lo)
    layers = []
    for layer in range(40):
        w = KTMoEWrapper(
            layer_idx=layer, num_experts=hi-lo, num_experts_per_tok=6, hidden_size=5120,
            moe_intermediate_size=2304, gpu_experts_mask=None, cpuinfer_threads=len(cores),
            threadpool_count=1, weight_path='/model/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe',
            chunked_prefill_size=8192, method='MXFP4', max_deferred_experts_per_token=4 if layer < 39 else 0,
            swiglu_limit=10.0,
        )
        if layer == 0:
            threads = workers()
            assert sorted(threads.values()) == list(range(len(cores))), threads
            for tid, i in threads.items():
                os.sched_setaffinity(tid, {cores[i]})
        rt.load_cpu_experts(w, torch.arange(hi-lo), mask, remap.cpu_checkpoint_ids(layer)[lo:hi])
        layers.append(w)
    check_affinity(cores)
    return layers


def check_affinity(cores):
    placed = [os.sched_getaffinity(tid) for tid, i in sorted(workers().items(), key=lambda p: p[1])]
    assert placed == [{i} for i in cores], placed
    print('workers', placed, flush=True)


def inputs(width, lo, hi):
    records = [ts for _, ts in samples(Path('/routes'), width)]
    assert len(records) == 56
    def stack(key):
        return torch.stack([torch.stack([t[key] for t in ts]) for ts in records])
    x, wt, expected = map(stack, ('hidden_states', 'topk_weights', 'kt_output'))
    ids = torch.full((56, 40, 2, width, 6), -1, dtype=torch.int64)
    for n, ts in enumerate(records):
        for i, t in enumerate(ts):
            for j, part in enumerate(partition(t['topk_ids'], wt[n, i], i == 39, lo, hi)):
                ids[n, i, j] = part
    assert x.shape == expected.shape == (56, 40, width, 5120)
    assert x.dtype == expected.dtype == torch.bfloat16 and wt.dtype == torch.float32
    return x, wt, ids, expected


def tasks(layers, bsz, x, wt, ids, out):
    # Like a captured graph, keep every tensor and reuse its task descriptors.
    return [tuple(w.moe.forward_task(bsz.data_ptr(), 6, ids[i, j].data_ptr(), wt[i].data_ptr(),
                                     x[i].data_ptr(), out[i+j].data_ptr(), i > 0 and j == 0)
                  for j in range(1 if i == 39 else 2)) for i, w in enumerate(layers)]


def compare(got, expected):
    assert torch.isfinite(got).all()
    diff = got.float() - expected.float()
    return dict(changed_layers=int(diff.flatten(2).any(2).sum()), changed_elements=int(diff.count_nonzero()),
                elements=diff.numel(), max_abs=float(diff.abs().max()),
                relative_l2=float(diff.norm() / expected.float().norm()),
                sha256=hashlib.sha256(got.view(torch.uint8).numpy()).hexdigest())


def run(label, rank, shared=None, clock=None, ready=None):
    split = shared is not None
    lo, hi = ((0, 83), (83, 165))[rank] if split else (0, 165)
    cores = range(8*rank, 8*rank+8) if split else range(16)
    layers = load(lo, hi, cores)
    os.sched_setaffinity(0, {16+8*rank})
    pool = layers[0].cpu_infer
    seq = 0
    for width in (1, 4):
        x, wt, ids, expected = inputs(width, lo, hi)
        bsz = torch.tensor([width], dtype=torch.int32)
        if split:
            peer = torch.frombuffer(shared, dtype=torch.bfloat16, count=x.numel()).view_as(x)
        out = peer if rank else torch.empty_like(x)
        work = [tasks(layers, bsz, x[n], wt[n], ids[n], out[n]) for n in range(56)]
        previous = None
        times = []
        for repeat in range(6):
            out.fill_(float('nan'))
            if split:
                ready.wait(timeout=300)
            elapsed = []
            for step in work:
                start = perf_counter_ns()
                for pair in step:
                    # Aligned single-writer words on x86, separate cache lines. Both
                    # submissions and the slower wait are inside the rank-0 clock.
                    if split:
                        seq += 1
                        if rank == 0:
                            clock[0] = seq
                        else:
                            while clock[0] < seq:
                                pass
                    for job in pair:
                        pool.submit(job)
                    pool.sync(len(pair)-1)
                    if split:
                        if rank == 1:
                            clock[16] = seq
                        else:
                            while clock[16] < seq:
                                pass
                elapsed.append((perf_counter_ns()-start)/1e6)
            if rank == 0:
                got = out + peer if split else out
                if previous is None:
                    previous = got.clone()
                    parity = compare(got, expected)
                    print('parity', label, width, parity, flush=True)
                    if not split:
                        assert torch.equal(got, expected)
                assert torch.equal(got, previous)
                if repeat:
                    times.append(elapsed)
            if split:
                ready.wait(timeout=60)
        check_affinity(cores)
        if rank == 0:
            row = dict(label=label, width=width, split=split, parity=parity, ms=times)
            Path(f'/out/{label}-{width}.json').write_text(json.dumps(row)+'\n')
            print('median ms', label, width, [median(t) for t in times], flush=True)


if __name__ == '__main__':
    mode, label = sys.argv[1:]
    if mode == 'single':
        run(label, 0)
    else:
        assert mode == 'split'
        ctx = mp.get_context('spawn')
        args = (ctx.RawArray('h', 56*40*4*5120), ctx.RawArray('Q', 32), ctx.Barrier(2))
        child = ctx.Process(target=run, args=(label, 1, *args))
        child.start()
        try:
            run(label, 0, *args)
            child.join(60)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.terminate()
