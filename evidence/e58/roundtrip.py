"""E58 isolated TP2 exchange. Never attach to a serving process or modify a shard."""
import json
import mmap
import os
from pathlib import Path
import runpy
import statistics
import time

import cuda.bindings.runtime as rt
import kt_kernel.kt_kernel_ext as ext
import torch
import torch.distributed as dist
from flashinfer import block_scale_interleave

from capture import Capture
from packed_engram import SNAPSHOT

H, I = 5120, 2304
loader = runpy.run_path('scripts/kt-export-bench.py')


def make_arena(snapshot, experts, pool):
    # Same native loader and arena offsets as the K2 prefill pipeline, with
    # four extra reference slots so CPU results can be checked after a move.
    n = len(experts)
    mask = torch.zeros(n, dtype=torch.bool)
    cfg = ext.moe.MOEConfig(n, 6, H, I, mask.data_ptr())
    cfg.layer_idx = 3
    cfg.swiglu_limit = 10.
    cfg.pool = pool.backend_
    cfg.max_len = 8
    cfg.quant_config.bits = 4
    cfg.quant_config.group_size = 32
    cfg.quant_config.zero_point = False
    sources = []
    for field, matrix in [('gate', 'w1'), ('up', 'w3'), ('down', 'w2')]:
        keys = [f'layers.3.ffn.experts.{e}.{matrix}' for e in experts]
        weights = [snapshot.get(k+'.weight') for k in keys]
        scales = [snapshot.get(k+'.scale').to(torch.bfloat16) for k in keys]
        sources.extend(weights + scales)
        setattr(cfg, field+'_projs', [[x.data_ptr() for x in weights]])
        setattr(cfg, field+'_scales', [[x.data_ptr() for x in scales]])
    cls = ext.moe.AMXFP4_KGroup_MOE
    size = cls.weight_arena_bytes(cfg)
    fd = os.memfd_create('e58')
    os.ftruncate(fd, size)
    arena = torch.frombuffer(mmap.mmap(fd, size), dtype=torch.uint8)
    cfg.weight_arenas = [arena.data_ptr()]
    moe = cls(cfg)
    order = torch.arange(n, dtype=torch.int64)
    pool.submit(moe.load_weights_task(order.data_ptr()))
    pool.sync()
    return moe, mask, fd, arena, moe.weight_arena_layout()[0]


def views(arena, layout):
    slots = []
    for g, u, d, *compact in layout:
        assert all(compact)
        tensors = []
        for start, rows, cols in ((u, I, H), (g, I, H), (d, H, I)):
            size = rows * cols // 2
            tensors.append(arena[start:start+size].view(rows, cols//2))
            tensors.append(arena[start+size:start+size+size//16].view(rows, cols//32))
        slots.append(tensors)
    assert len(slots) == 8
    return slots


def inverse_scale_order(t):
    # Label each scale by its byte offset, then ask FlashInfer where it went.
    labels = torch.arange(t.numel(), device=t.device).reshape_as(t)
    assert t.numel() < 1 << 24
    order = sum(block_scale_interleave((labels >> shift).byte()).long() << shift
                for shift in (0, 8, 16))
    return order.flatten().argsort()


def copy_rows(dst, src):
    assert dst.shape == src.shape and dst.element_size() == src.element_size() == 1
    kind = rt.cudaMemcpyKind
    direction = kind.cudaMemcpyHostToDevice if dst.is_cuda else kind.cudaMemcpyDeviceToHost
    status, = rt.cudaMemcpy2DAsync(dst.data_ptr(), dst.stride(0), src.data_ptr(), src.stride(0),
                                   src.size(1), src.size(0), direction, torch.cuda.current_stream().cuda_stream)
    if status != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(status)


def exchange(moves, incoming, resident, inverse, table, indices):
    # Both processes finish using the current placement before either writes.
    torch.cuda.synchronize()
    dist.barrier()
    # Disjoint rows of up/gate and columns of down. Stage incoming bytes
    # before reusing their CPU slots on this stream.
    for host, stage, _ in moves:
        copy_rows(stage, host)
    outgoing = list(resident)
    for j in (1, 3):
        src = resident[j]
        outgoing[j] = src.flatten(1).index_select(1, inverse[j]).view_as(src)
    for host, _, (j, i, rows) in moves:
        copy_rows(host, outgoing[j][i, rows])
    for j, dst in enumerate(resident):
        src = incoming[j]
        if j in inverse:
            src = block_scale_interleave(src).view_as(dst)
        dst.copy_(src)
    # All captured batches read this same allocation on replay.
    table[indices] = table[indices.flip(0)]
    torch.cuda.synchronize()
    dist.barrier()


def main(rank):
    assert torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method='file:///tmp/e58-rendezvous', rank=rank, world_size=2)
    torch.set_num_threads(1)
    torch.manual_seed(58)
    snap = loader['Snapshot'](Path('/hfm/snapshots') / SNAPSHOT)
    hot = sorted(json.loads(Path('config/expert-map-el8-mix-219.json').read_text())['gpu']['3'])
    cold = sorted(set(range(384)) - set(hot))[:4]
    hot = hot[:4]
    msg = [None]
    pool = moe = None
    if rank == 0:
        wc = ext.WorkerPoolConfig()
        wc.subpool_count = 1
        wc.subpool_numa_map = [0]
        wc.subpool_thread_count = [16]
        pool = ext.CPUInfer(wc)
        moe, mask, fd, arena, layout = make_arena(snap, cold + hot, pool)
        msg[0] = (os.getpid(), fd, len(arena), layout)
    dist.broadcast_object_list(msg, src=0)
    if rank == 1:
        pid, owner_fd, size, layout = msg[0]
        fd = os.open(f'/proc/{pid}/fd/{owner_fd}', os.O_RDWR)
        arena = torch.frombuffer(mmap.mmap(fd, size), dtype=torch.uint8)
    status, = rt.cudaHostRegister(arena.data_ptr(), len(arena), rt.cudaHostRegisterPortable)
    if status != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(status)
    slots = views(arena, layout)
    original = [[t.clone() for t in slot] for slot in slots]

    def gpu(ids):
        return loader['resident_layout'](snap, 3, ids, rank, 2, I, 'cuda')

    x = torch.randn(1, H, dtype=torch.bfloat16)
    weights = torch.tensor([[.75, .25, 0., 0., 0., 0.]])
    batch = torch.tensor([1], dtype=torch.int32)

    def forward(i):
        ids = torch.tensor([[i, -1, -1, -1, -1, -1]], dtype=torch.int64)
        y = torch.empty_like(x)
        pool.submit(moe.forward_task(batch.data_ptr(), 6, ids.data_ptr(), weights.data_ptr(),
                                     x.data_ptr(), y.data_ptr(), False))
        pool.sync()
        assert torch.isfinite(y).all() and y.abs().sum() > 0
        return y

    if rank == 0:
        expected = [forward(i) for i in range(8)]
    resident = gpu(hot)

    def check(count):
        for i, slot in enumerate(slots):
            ref = i+4 if i < count else i
            assert all(torch.equal(a, b) for a, b in zip(slot, original[ref])), ('CPU bytes', i)
            if rank == 0:
                assert torch.equal(forward(i), expected[ref]), ('CPU output', i)
        for j, t in enumerate(gpu(cold[:count] + hot[count:])):
            assert torch.equal(resident[j], t), ('GPU bytes', rank, j)

    check(0)
    table = torch.arange(384, device='cuda', dtype=torch.int32)
    captures = [Capture(rank, b, resident, pool, moe, loader['run_sm120_mxfp4_moe'], table)
                for b in range(1, 5)]

    def check_graphs(swapped):
        reference = gpu(cold[:1]+hot[1:] if swapped else hot)
        for capture in captures:
            capture.check(swapped, reference)

    check_graphs(False)
    results = dict(snapshot=SNAPSHOT, rank=rank, layer=3, cold=cold, hot=hot, topk=6, deferred=4, ms={})
    inverse = {j: inverse_scale_order(resident[j][:1]) for j in (1, 3)}
    for count in (1, 2, 4):
        dst = [t[:count] for t in resident]
        stage = [torch.empty_like(t) for t in dst]
        moves = []
        for i, slot in enumerate(slots[:count]):
            for k, host in enumerate(slot):
                if k < 4:
                    j = k % 2
                    rows = slice(0, I//2) if k < 2 else slice(I//2, I)
                    host = host.chunk(2, dim=0)[rank]
                else:
                    j, rows = k-2, slice(None)
                    host = host.chunk(2, dim=1)[rank]
                moves.append((host, stage[j][i, rows], (j, i, rows)))
        idx = torch.arange(count, device='cuda')
        transfers = moves, stage, dst, inverse, table, torch.stack((idx, idx+219))
        exchange(*transfers)
        check(count)
        if count == 1:
            check_graphs(True)
        exchange(*transfers)
        check(0)
        if count == 1:
            check_graphs(False)
            results['graph_checks'] = len(captures)*4*3
        times = []
        dist.barrier()
        for _ in range(60):
            start = time.perf_counter_ns()
            exchange(*transfers)
            times.append((time.perf_counter_ns()-start)/1e6)
        check(0)
        assert torch.equal(table.cpu(), torch.arange(384))
        results['ms'][count] = times
        print(rank, count, statistics.median(times), 'ms', flush=True)
    dist.barrier()
    status, = rt.cudaHostUnregister(arena.data_ptr())
    if status != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(status)
    os.close(fd)
    dist.destroy_process_group()
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    torch.multiprocessing.spawn(main, nprocs=2)
