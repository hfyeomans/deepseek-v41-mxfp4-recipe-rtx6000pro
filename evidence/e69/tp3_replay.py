"""Run the layer 0 comparison with real three-card collectives. Requires direct.patch and a local 1214 snapshot."""
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from b12x.comm import pcie
from b12x.comm.pcie._oneshot_preparation import _prepare_plain_call
from b12x.preparation import prepare_default

import layer0_replay as layer0
import router_replay as router
from audit_replay import read_inputs
from tp3_reduce import capture, prepare


def collective(device, method, rows=None):
    small = method == 'oneshot'
    if rows is None:
        rows = 512 if small else 1536
    src = torch.zeros((rows, 5120), device=device, dtype=torch.bfloat16)
    out = torch.zeros_like(src)
    if small:
        channel = pcie.AllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD, device=device, single_channel=True,
            max_size=src.nbytes, eager_buffer_bytes=src.nbytes)
        assert channel.algorithm == 'oneshot'
        plan = channel.plan(src, out=out)
        prepare_default(plan.request(name=method, prepare_call=lambda state: _prepare_plain_call(state, inp=src, out=out)))
    else:
        channel = pcie.DmaAllReduce(exchange_group=dist.group.WORLD, device=device, max_bytes=src.nbytes,
                                    fp8='off', use_ar_add3=method == 'direct')
        plan = prepare(channel, src, out)
    graph = capture(channel, lambda: channel.all_reduce(src, plan=plan, out=out))
    return channel, plan, graph, src, out


def replay(layer, weights, rank_weights, tail, operation, policy, bias):
    _, _, graph, src, out = operation
    rows = len(src)
    splits, residual, controls, (part,) = layer0.attention_parts(layer, weights, [rank_weights], *tail, rows, policy)
    src.copy_(part)
    out.fill_(torch.nan)
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    y, next_controls = layer0.mix(layer, residual, splits, out, controls)
    logits = torch.empty((rows, 384), device=src.device)
    scratch = torch.empty((5, rows, 384), device=src.device) if policy == 'fixed' else None
    router.project(y, layer['ffn.gate.weight'], logits, scratch)
    live = slice(0, layer0.LIVE)
    data = router.select(logits, bias, live)
    data.update(total=out[live].cpu(), residual=residual[live].cpu(), ffn=y[live].cpu())
    assert all(t.isfinite().all() for t in data.values())
    # Within a graph the combined output must agree byte for byte across all ranks.
    digest = hashlib.sha256()
    for tensor in data.values():
        digest.update(tensor.contiguous().view(torch.uint8).numpy())
    hashes = [None] * 3
    dist.all_gather_object(hashes, digest.hexdigest())
    assert len(set(hashes)) == 1
    return data, part[live].cpu(), hashes[0], tuple(x[live] for x in next_controls)


def replay_cases(corpus):
    cases = list(layer0.prompts())
    if corpus:
        docs = read_inputs(corpus)
        cases.extend((name, ids) for name, ids in docs.items() if name.startswith('new-'))
        # Neither the 509 active tokens nor their 128 predecessors overlap the original tail.
        rng = random.Random(6910)
        span = 128 + layer0.LIVE
        for name, ids in docs.items():
            stop = rng.randint(span, len(ids) - span)
            cases.append((f'interior:{name}', ids[:stop]))
    return cases


def worker(rank, url, snapshot, corpus):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3)
    ops = {name: collective(torch.device('cuda', rank), name) for name in ('oneshot', 'ring', 'direct')}
    layer, weights, table = layer0.load(snapshot)
    shard = layer0.rank_weights(layer, rank)
    bias = layer['ffn.gate.bias']
    centered = router.center(bias)
    for case, fingerprint, tail in layer0.tails(layer, weights, table, replay_cases(corpus)):
        window_start = int(tail[2][0])
        for policy, large, correction in [('control', 'ring', bias), ('fixed', 'direct', centered)]:
            (a, x, h1, _), (b, y, h2, _) = [replay(layer, weights, shard, tail, ops[k], policy, correction)
                                            for k in ('oneshot', large)]
            diff = {k: int((a[k] != b[k]).sum()) for k in a}
            sets = [data['ids'].sort().values for data in (a, b)]
            changed = (sets[0] != sets[1]).any(1).nonzero().flatten().tolist()
            parts = [None] * 3
            dist.all_gather_object(parts, int((x != y).sum()))
            misses = []
            for data, chosen in zip((a, b), sets):
                ref = layer0.reference_sets(layer, data['ffn'])
                misses.append((chosen != ref).any(1).nonzero().flatten().tolist())
            vs_control = None
            if policy == 'control':
                baseline = sets
            else:
                small, large_path = [(sets[0] != old).any(1) for old in baseline]
                vs_control = dict(small=int(small.sum()), large=int(large_path.sum()),
                                  neither=(small & large_path).nonzero().flatten().tolist())
            if rank == 0:
                print(json.dumps(dict(case=case, ids=fingerprint, window_start=window_start, policy=policy,
                                      parts=parts, elements=diff, changed_sets=changed, vs_fp64_sets=misses,
                                      vs_control=vs_control, hashes=[h1, h2])), flush=True)
            if policy == 'fixed':
                assert not any(diff.values()) and not any(parts), (case, diff, parts)
                assert not any(misses), (case, misses)
            elif case == '04-benchmarks':
                assert changed == [0, 234, 287, 319, 328, 332, 389, 401, 501], 'live control did not reproduce'
    dist.barrier()
    for channel, *_ in ops.values():
        channel.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    corpus = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(worker, ((Path(folder) / 'group').as_uri(), Path(sys.argv[1]), corpus), nprocs=3)
