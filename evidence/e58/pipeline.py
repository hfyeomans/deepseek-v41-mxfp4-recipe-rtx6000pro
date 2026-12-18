"""E58l.3: TP2 DMA and publication stress, not a serving benchmark."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Event
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from backup import SIZES
from versioned import H, I, kt, rt


LAYERS = 40
clock = time.perf_counter_ns


def staging(rank):
    # Reuse one synthetic pinned arena for every layer. Same pitches, scale
    # conversion, copy sizes and stream dependencies as the one-layer check.
    stride = 22118400
    arena = torch.ones(165*stride, dtype=torch.uint8, pin_memory=True)
    layout = kt.ArenaLayout(arena.nbytes, 0, stride//3, 2*stride//3, stride)
    stage = object.__new__(kt.LayerwisePrefillCoordinator)
    stage.hidden, stage.inter, stage.inter_tp = H, I, I//2
    stage.n_cpu, stage.tp_rank, stage._cuda_rt = 165, rank, rt
    stage.arenas = {i: SimpleNamespace(layout=layout, base=arena.data_ptr(), owner=arena) for i in range(LAYERS)}
    stage.slots = kt._StreamedExpertSlots(165, H, I//2, I, torch.device('cuda'))
    stage.copy_stream = torch.cuda.Stream()
    stage.staged_ready, stage.gemm_done = torch.cuda.Event(), torch.cuda.Event()
    stage.pipeline = kt.PrefillPipeline(list(range(LAYERS)))
    return stage


def run(rank, reverse, cap):
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method='file:///tmp/e58-pipe', rank=rank, world_size=2)
    torch.manual_seed(58+rank)
    stage = staging(rank)
    with Path(__file__).with_name('calibrated.jsonl').open() as f:
        short = [c['need'] for c in json.loads(next(f))['curves'] if c['case'] == 'short' and c['launch'] == 'live21']
    weights = [torch.randint(1, 256, (LAYERS, cap, k), dtype=torch.uint8, pin_memory=True) for k in SIZES]
    dst = [torch.empty_like(t, device='cuda') for t in weights]
    copies = [[(b[i,j], a[i,j]) for j in range(cap) for a,b in zip(weights, dst)] for i in range(LAYERS)]
    tables = torch.empty((LAYERS, 385), device='cuda', dtype=torch.int32)
    home = torch.arange(385, device='cuda', dtype=torch.int32)
    home[-1] = -1
    ready = [torch.cuda.Event() for _ in range(LAYERS)]
    stream = torch.cuda.Stream()

    def issue(i):
        with torch.cuda.device(rank), torch.cuda.stream(stream):
            for target, source in copies[i]:
                target.copy_(source, non_blocking=True)
            tables[i].copy_(home)
            ready[i].record()

    def worker(i):
        issue(i)
        ready[i].synchronize()
        return clock()

    def trial(kind, case, rep, fault=False):
        for d in dst:
            d.zero_()
        tables.fill_(-2)
        if kind == 'fixed':
            tables.copy_(home)
        torch.cuda.synchronize()
        dist.barrier()
        start = clock()
        versions, released = [], []
        if fault and rank == 1:
            time.sleep(.020)
        if kind == 'drain':
            for i in range(LAYERS):
                issue(i)
            ready[-1].synchronize()
            versions = [clock()]*LAYERS
            dist.barrier()
        elif kind == 'ordered':
            futures = [pool.submit(worker, i) for i in range(LAYERS)]
        elif kind == 'events':
            issue(0)
            issue(1)
        # Under fault injection abandon the first logical reader after issue.
        # The replacement must join outstanding work, not recycle its events.
        cancelled_at = None
        if fault:
            gate = Event()
            blocker = readers.submit(gate.wait, 5)
            reader = readers.submit(tables[0].cpu)
            assert reader.cancel()
            cancelled_at = clock()
            gate.set()
            assert blocker.result() and reader.cancelled()
        for i in range(LAYERS):
            if case == 'short':
                needs = short[rep%2]
                time.sleep((needs[i]-(needs[i-1] if i else 0))/1e9)
            if kind in ('events', 'ordered'):
                if kind == 'events':
                    ready[i].synchronize()
                    versions.append(clock())
                else:
                    versions.append(futures[i].result(timeout=10))
                dist.barrier()
            released.append(clock())
            if case == 'streamed':
                if i == 0:
                    stage.begin_forward(1097)
                else:
                    stage._stage(i)
            if kind == 'events' and i+2 < LAYERS:
                issue(i+2)
            if case == 'streamed':
                stage.staged_ready.synchronize()
                stage.pipeline.layer_begin(i, 1097)
                stage.pipeline.layer_end(i)
            if fault:
                assert torch.equal(tables[i], home)
                for target, source in copies[i]:
                    assert torch.equal(target.cpu(), source)
        end = clock()
        assert torch.equal(tables, home.expand_as(tables))
        samples = [None, None]
        dist.all_gather_object(samples, (start, versions, released, end, cancelled_at))
        if kind != 'fixed':
            for i in range(LAYERS):
                assert max(s[1][i] for s in samples) <= min(s[2][i] for s in samples)
            if fault:
                assert samples[0][4] < samples[1][1][0] <= samples[0][2][0]
        if rank == 0 and rep >= 0:
            origin = min(s[0] for s in samples)
            print(json.dumps(dict(cap=cap, reverse=reverse, kind=kind, case=case, rep=rep, fault=fault,
                                  first_ns=max(s[2][0] for s in samples)-origin,
                                  elapsed_ns=max(s[3] for s in samples)-origin)), flush=True)

    with ThreadPoolExecutor(max_workers=1) as pool, ThreadPoolExecutor(max_workers=1) as readers:
        arms = ['fixed', 'drain', 'ordered', 'events']
        if reverse:
            arms.reverse()
        for case in ('short', 'streamed'):
            for rep in range(-1, 4):
                for kind in arms:
                    trial(kind, case, rep)
            for kind in ('ordered', 'events'):
                trial(kind, case, 4, fault=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    reverse = {'forward': False, 'reverse': True}[sys.argv[1]]
    torch.multiprocessing.spawn(run, args=(reverse, int(sys.argv[2])), nprocs=2)
