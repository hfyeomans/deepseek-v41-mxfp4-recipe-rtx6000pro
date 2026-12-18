"""Time synthetic TP2 backup returns after the server stops. No model or shard IO."""
import json
import os
import random
import sys
import time

import torch
import torch.distributed as dist


# Per-rank w13, s13, w2, s2 in the resident MXFP4 layout.
MATRIX = 5120 * (2304 // 2)
SIZES = (MATRIX, MATRIX // 16, MATRIX // 2, MATRIX // 32)


def plan(src, dst, n, order):
    if order is None:
        return [(d[:n], s[:n]) for s, d in zip(src, dst, strict=True)]
    return [(d[j], s[i]) for i, j in enumerate(order) for s, d in zip(src, dst, strict=True)]


def run(rank, reverse):
    os.sched_setaffinity(0, range(rank * 8, rank * 8 + 8))
    torch.set_num_threads(8)
    assert torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method='file:///tmp/e58-backup', rank=rank, world_size=2)
    torch.manual_seed(58 + rank)
    sizes = [9, 165, 174]
    arms = ['bulk', 'scattered', 'scattered_host']
    if reverse:
        sizes.reverse()
        arms.reverse()
    src = [torch.randint(256, (max(sizes), k), device='cuda', dtype=torch.uint8) for k in SIZES]
    dst = [torch.empty_like(x) for x in src]
    # Each process owns half the original CPU bytes. Grant contiguous copies
    # rather than strided writes into a live KT arena.
    host = torch.arange(1, max(sizes)+1, dtype=torch.uint8)[:, None].expand(-1, sum(SIZES)).contiguous()
    target = torch.empty_like(host)
    for n in sizes:
        order = random.Random(58).sample(range(n), n)
        indices = torch.tensor(order, device='cuda')
        for arm in arms:
            scattered = arm != 'bulk'
            restore_host = arm == 'scattered_host'
            copies = plan(src, dst, n, order if scattered else None)
            for d in dst:
                d.zero_()
            target.zero_()
            torch.cuda.synchronize()
            samples = []
            for _ in range(33):
                dist.barrier()
                start = time.perf_counter_ns()
                for d, s in copies:
                    d.copy_(s)
                if restore_host:
                    target[:n].copy_(host[:n])
                torch.cuda.synchronize()
                dist.barrier()
                samples.append(time.perf_counter_ns() - start)
            for s, d in zip(src, dst, strict=True):
                assert torch.equal(s[:n], d.index_select(0, indices) if scattered else d[:n])
                assert not d[n:].any()
            if restore_host:
                assert torch.equal(host[:n], target[:n])
            assert not target[n if restore_host else 0:].any()
            ranks = [None, None]
            dist.all_gather_object(ranks, samples[3:])
            if rank == 0:
                print(json.dumps(dict(reverse=reverse, slots=n, arm=arm, bytes_per_rank=n*sum(SIZES),
                                      ns=ranks)), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    reverse = {'forward': False, 'reverse': True}[sys.argv[1]]
    torch.multiprocessing.spawn(run, args=(reverse,), nprocs=2)
