"""E58l.2: one drained TP2 layer, immutable KT originals and host backups."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cuda.bindings.runtime as rt
import kt_kernel.kt_kernel_ext as ext
import torch
import torch.distributed as dist

from roundtrip import Capture, H, I, SNAPSHOT, loader, make_arena

# Import the two files mounted by probe.sh without booting the SGLang server.
import kt_contract
sys.modules['sglang.srt.layers.moe.kt_contract'] = kt_contract
import kt_prefill as kt


class ShadowCapture(Capture):
    num_experts = 169


def prefill(rank, arena, layout, reference):
    # The prefill reader is legal only after restoration. It must still see the
    # original 165 slots, never the four appended decode-only experts.
    stream = object.__new__(kt.LayerwisePrefillCoordinator)
    stream.hidden, stream.inter, stream.inter_tp = H, I, I//2
    stream.n_cpu, stream.tp_rank, stream._cuda_rt = 165, rank, rt
    lay = kt.ArenaLayout.from_kt([layout[:165]], layout[165][0], 165)
    stream.arenas = {3: SimpleNamespace(layout=lay, base=arena.data_ptr())}
    s = stream.slots = kt._StreamedExpertSlots(165, H, I//2, I, torch.device('cuda'))
    stream.copy_stream = torch.cuda.Stream()
    stream.staged_ready, stream.gemm_done = torch.cuda.Event(), torch.cuda.Event()
    stream.pipeline = kt.PrefillPipeline([3])
    stream.gemm_done.record()
    stream.begin_forward(1024)
    torch.cuda.current_stream().wait_event(stream.staged_ready)
    stream.pipeline.layer_begin(3, 1024)
    staged = [s.w13, s.s13, s.w2, s.s2]
    assert all(torch.equal(x, y) for x, y in zip(staged, reference, strict=True))
    x = torch.randn(1024, H, device='cuda', dtype=torch.bfloat16)
    ids = torch.arange(6144, device='cuda').reshape(1024, 6) % 165
    weights = torch.full_like(ids, 1/6, dtype=torch.float32)
    fused = loader['run_sm120_mxfp4_moe']
    actual = fused(x, ids, weights, *staged, 10., 2, rank)
    expected = fused(x, ids, weights, *reference, 10., 2, rank)
    assert torch.isfinite(actual).all() and actual.abs().sum() > 0 and torch.equal(actual, expected)
    assert stream.pipeline.layer_end(3) is None


def main(rank, reverse):
    assert torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method='file:///tmp/versioned', rank=rank, world_size=2)
    torch.set_num_threads(1)
    torch.manual_seed(58)
    snap = loader['Snapshot'](Path('/hfm/snapshots') / SNAPSHOT)
    hot = sorted(json.loads(Path('config/expert-map-el8-mix-219.json').read_text())['gpu']['3'])
    cold = sorted(set(range(384)) - set(hot))
    positions = [0, 73, 143, 218]
    msg = [None]
    pool = moe = None
    if rank == 0:
        wc = ext.WorkerPoolConfig()
        wc.subpool_count, wc.subpool_numa_map, wc.subpool_thread_count = 1, [0], [16]
        pool = ext.CPUInfer(wc)
        moe, mask, fd, arena, layout = make_arena(snap, cold + [hot[j] for j in positions], pool)
        msg[0] = (os.getpid(), fd, len(arena), layout)
    dist.broadcast_object_list(msg, src=0)
    if rank == 1:
        pid, owner, size, layout = msg[0]
        fd = os.open(f'/proc/{pid}/fd/{owner}', os.O_RDWR)
        arena = torch.frombuffer(mmap.mmap(fd, size), dtype=torch.uint8)
    status, = rt.cudaHostRegister(arena.data_ptr(), len(arena), rt.cudaHostRegisterPortable)
    assert status == rt.cudaError_t.cudaSuccess
    digest = hashlib.sha256(arena.numpy()).hexdigest()
    gpu = loader['resident_layout']
    resident = gpu(snap, 3, hot, rank, 2, I, 'cuda')
    original = [t.clone() for t in resident]
    cpu_ref = gpu(snap, 3, cold, rank, 2, I, 'cuda')
    home = torch.arange(384, device='cuda', dtype=torch.int32)
    table = home.clone()
    graphs = [ShadowCapture(rank, batch, resident, pool, moe, loader['run_sm120_mxfp4_moe'], table)
              for batch in range(1, 5)]
    expected = []
    for g in graphs:
        g.check(False, original)
        if rank == 0:
            expected.append([t.clone() for t in g.outputs])
    prefill(rank, arena, layout, cpu_ref)
    # The timer starts with all the displaced weights already provisioned.
    # These snapshots are separate from the KT bytes used by the CPU reader.
    backup = [t[positions].cpu().pin_memory() for t in original]
    incoming = [t[:4].cpu().pin_memory() for t in cpu_ref]
    timings = {}
    for n in ([4, 2, 1] if reverse else [1, 2, 4]):
        active = home.clone()
        for i, j in enumerate(positions[:n]):
            active[j], active[219+i] = 384+i, j
        assert active.unique().numel() == 384
        targets = [(t[j], b[i], c[i]) for i, j in enumerate(positions[:n])
                   for t, b, c in zip(resident, backup, incoming, strict=True)]

        def install(restore):
            for dst, old, new in targets:
                dst.copy_(old if restore else new, non_blocking=True)
            table.copy_(home if restore else active)
            torch.cuda.synchronize()

        install(False)
        dist.barrier()
        assert torch.equal(table, active)
        moved = [t.clone() for t in original]
        for i, j in enumerate(positions[:n]):
            for dst, src in zip(moved, cpu_ref, strict=True):
                dst[j].copy_(src[i])
        assert all(torch.equal(x, y) for x, y in zip(resident, moved, strict=True))
        if n == 1:
            for g in graphs:
                g.check(True, moved, demoted=384)
        del moved
        dist.barrier()
        install(True)
        times = []
        for _ in range(60):
            install(False)
            dist.barrier()
            start = time.perf_counter_ns()
            install(True)
            times.append((time.perf_counter_ns()-start)/1e6)
            dist.barrier()
        timings[n] = times
        assert torch.equal(table, home)
        assert all(torch.equal(x, y) for x, y in zip(resident, original, strict=True))
        for b, g in enumerate(graphs):
            g.check(False, original)
            if rank == 0:
                assert all(torch.equal(x, y) for x, y in zip(g.outputs, expected[b], strict=True))
        prefill(rank, arena, layout, cpu_ref)
    assert hashlib.sha256(arena.numpy()).hexdigest() == digest
    dist.barrier()
    status, = rt.cudaHostUnregister(arena.data_ptr())
    assert status == rt.cudaError_t.cudaSuccess
    os.close(fd)
    dist.destroy_process_group()
    print(json.dumps(dict(snapshot=SNAPSHOT, layer=3, rank=rank, reverse=reverse, positions=positions,
                          arena_sha256=digest, stride=layout[1][0]-layout[0][0],
                          gpu_bytes=sum(t.nbytes for t in backup)//4, ms=timings)), flush=True)


if __name__ == '__main__':
    torch.multiprocessing.spawn(main, args=(sys.argv[1:] == ['reverse'],), nprocs=2)
