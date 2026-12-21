"""Test direct.patch against stock TP3 all-reduce and separate RS + AG. No weights or server."""
import json
import statistics
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from b12x.comm import pcie
from b12x.comm.pcie import _dma_preparation
from b12x.preparation import PreparationRequest, prepare_default


def cases(rows):
    for seed in (6904, 6905):
        rng = torch.Generator().manual_seed(seed)
        shape = (3, rows, 5120)
        # The inputs and their exact sum in units of 1/256 fit in BF16 and FP32 respectively.
        units = torch.randint(-255, 256, shape, generator=rng, dtype=torch.int32)
        units <<= torch.randint(0, 13, shape, generator=rng, dtype=torch.int32)
        for i, start in enumerate(range(0, rows, rows // 3)):
            units[:, start, 0] = torch.tensor([256, 1, -256]).roll(i)
        expected = units.sum(0).float().div_(256).bfloat16()
        assert (expected[::rows // 3, 0] == 1 / 256).all()
        yield seed, units.float().div_(256).bfloat16(), expected


def prepare(channel, source, result):
    query = pcie.dma_query_from_metadata(channel, shape=tuple(source.shape), dtype=source.dtype)
    plan = pcie.plan(query, runtime=channel)
    prepare_default(PreparationRequest(
        name='tp3', plan=plan,
        prepare_call=lambda state: _dma_preparation.prepared_call(state, inp=source, out=result)))
    return plan


def capture(channel, method):
    method()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with channel.capture(), torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        method()
    return graph


def measure(graph):
    samples = []
    for _ in range(21):
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(1000 * start.elapsed_time(end) / 50)
    slowest = torch.tensor(samples)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return round(statistics.median(slowest.tolist()), 2)


def stress(rank, channel):
    # Switch piece counts without host barriers. Reusing input storage tests for early overwrite.
    graphs = []
    for rows in (3, 1920, 129, 1536):
        x = torch.zeros((rows, 5120), device=rank, dtype=torch.bfloat16)
        plan = prepare(channel, x, torch.empty_like(x))
        graph = capture(channel, lambda: channel.all_reduce(x, plan=plan, out=x))
        graphs.append((graph, x, plan))
    errors = torch.zeros((), device=rank, dtype=torch.int64)
    for i in range(32):
        for graph, x, plan in graphs:
            # At 2**25, adding one in FP32 before cancelling loses it. Rank order cancels first.
            x.fill_((2**25, -(2**25), i + 1)[rank])
            graph.replay()
            errors += (x != i + 1).sum()
    assert not errors.item(), (rank, errors.item())


def screen(rank, stock, direct, rows, memop):
    source = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=rank)
    result = torch.empty_like(source)
    shard = torch.empty_like(source[:rows // 3])
    plan = prepare(stock, source, result)
    candidate = prepare(direct, source, result)

    def once():
        stock.reduce_scatter(source, plan=plan, out=shard)
        stock.all_gather(shard, plan=plan, out=result.view(3, *shard.shape))

    graphs = {
        'ring': capture(stock, lambda: stock.all_reduce(source, plan=plan, out=result)),
        'once': capture(stock, once),
        'direct': capture(direct, lambda: direct.all_reduce(source, plan=candidate, out=result)),
    }
    order = [*graphs, *reversed(graphs)]
    for seed, parts, expected in cases(rows):
        source.copy_(parts[rank])
        # In the ring each third starts on a different GPU. The first addition rounds there.
        ring_output = torch.empty_like(expected)
        for i, dst in enumerate(ring_output.chunk(3)):
            a, b, c = parts[:, i * len(dst):(i + 1) * len(dst)].roll(-i, 0)
            dst.copy_((a + b) + c)
        misses = {}
        for key in order:
            result.fill_(torch.nan)
            graphs[key].replay()
            actual = result.cpu()
            misses[key] = int((actual != expected).sum())
            assert torch.equal(source.cpu(), parts[rank])
            assert torch.equal(actual, ring_output if key == 'ring' else expected), (rank, key, seed, misses)
        assert misses['ring'] > 0
        if rank == 0:
            print(json.dumps(dict(memop=memop, rows=rows, seed=seed, elements=expected.numel(), misses=misses)), flush=True)
    for key in order:
        for _ in range(10):
            graphs[key].replay()
        torch.cuda.synchronize()
        us = measure(graphs[key])
        assert torch.equal(result.cpu(), ring_output if key == 'ring' else expected)
        if rank == 0:
            print(json.dumps(dict(memop=memop, rows=rows, method=key, median_us=us)), flush=True)


def worker(rank, rendezvous):
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=3)
    for memop in (False, True):
        opts = dict(exchange_group=dist.group.WORLD, device=torch.device('cuda', rank),
                    max_bytes=1920 * 5120 * 2, fp8='off', use_rs_1hop=True, use_memop_sync=memop)
        stock = pcie.DmaAllReduce(**opts)
        direct = pcie.DmaAllReduce(**opts, use_ar_add3=True)
        assert stock._use_memop_sync == direct._use_memop_sync == memop
        for rows in (1536, 1920):
            screen(rank, stock, direct, rows, memop)
        stress(rank, direct)
        dist.barrier()
        if rank == 0:
            print(json.dumps(dict(memop=memop, in_place=128, errors=0)), flush=True)
        direct.close()
        stock.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(worker, ((Path(folder) / 'group').as_uri(),), nprocs=3)
