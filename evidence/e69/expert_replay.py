"""Cross both expert paths on three GPUs, then replay their effect on layer 1. See E69 for the pins."""
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from b12x._lib.dense_gemm.execution import dense_gemm
from b12x._lib.quant.mxfp8_rows import swiglu_quantize_mxfp8_rows_cute
from b12x.moe import fused_moe as moe
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from safetensors import safe_open

import carry_replay as carry
import layer0_replay as layer0
import router_replay as router
from carry_replay import fingerprint
from layer0_replay import LIVE
from tp3_replay import collective, replay, replay_cases


def load(snapshot, rank, index=0, *, scale_scratch=None):
    with safe_open(snapshot / f'model-{index+3:05}-of-00048.safetensors', framework='pt') as file:
        def get(name):
            return file.get_tensor(f'layers.{index}.ffn.' + name)

        def part(name, div):
            width = 768 // div
            x = get('shared_experts.' + name)
            return x.narrow(int(name.startswith('w2')), rank * width, width).contiguous().cuda()

        up = layer0.pack(*(torch.cat([part(f'w{i}.{suffix}', div) for i in (1, 3)])
                           for suffix, div in [('weight', 1), ('scale', 32)]))
        down = layer0.pack(part('w2.weight', 1), part('w2.scale', 32))

        def matrix(down, scale):
            # Only the down projection splits along the packed dimension (two values/byte, 32/scale).
            width = 768 // (32 if scale else 2) if down else 768
            name = 'scale' if scale else 'weight'
            parts = [get(f'experts.{i}.w{p}.{name}').view(torch.uint8).narrow(int(down), rank * width, width)
                     for i in range(384) for p in ((2,) if down else (3, 1))]
            return torch.stack(parts).view(384, -1, parts[0].shape[1]).cuda()

        ones = torch.ones(384, device='cuda')
        packed = moe.PackedWeights(matrix(False, False), matrix(True, False), matrix(False, True),
                                   matrix(True, True), ones, ones)
        plan = moe.plan_weights(
            source=moe.PackedSource(format='fp4_e8m0_k32', w13_layout='w13'),
            constraints=moe.WeightPlanConstraints(scale_compression='csf') if scale_scratch is not None else None,
            activation=moe.ActivationSpec(mode='a8', nonlinearity='silu', io_dtype=torch.bfloat16, swiglu_limit=10.),
            geometry=moe.MoEGeometry(num_experts=384, hidden_size=5120, intermediate_size=768))
        return (up, down), moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scale_scratch)


def routed(experts, x, ids, weights):
    # Both exported graphs use the materialized kernels. The standalone 512-row heuristic picks M16.
    tactic = moe.MoeDecodeConfig(backend='dynamic', route_planner='internal', max_active_clusters=None,
                                 dynamic_tile_m=32, dynamic_route_mode='grouped', packed_m32=True)
    plan = moe.plan_execution(experts=experts, capacity=moe.ExecutionCapacity(max_tokens=len(x), top_k=6),
                              override=tactic)
    out = torch.full_like(x, torch.nan)
    args = dict(a=x, topk_ids=ids, topk_weights=weights, output=out, input_scales_static=True)

    def prepare(state):
        spec, = state.scratch.scratch_specs()
        arena = torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
        binding = state.bind(**args, scratch=arena)
        return PreparedCall(run=lambda: state.run(binding), owners=(arena, binding))

    # The default session retains plans and their layer weights for the life of the process.
    with PreparationSession(device=x.device, autotune=False, compile_workers=0, reclaim_programs=False) as session:
        session.prepare((plan.request(name='expert', prepare_call=prepare),))
        spec, = plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
        binding = moe.bind(plan, **args, scratch=scratch)
        assert binding.deterministic_output and binding.decode_config == tactic
        moe.run(binding=binding)
    return out


def shared(ws, x, residual):
    m = len(x)

    def project(x, k, weight, add=None):
        values, rows, scales = [torch.empty(shape, dtype=dt, device='cuda') for shape, dt in zip(
            mxfp8.dense_rows_storage_shapes(m, k), (torch.float8_e4m3fn, torch.uint8, torch.uint8))]
        if k == 5120:
            mxfp8.quantize_mxfp8_rows_cute(x, values, rows, scales, min_amax=1e-4)
        else:
            swiglu_quantize_mxfp8_rows_cute(x, values, rows, scales, limit=10., min_amax=1e-4)
        out = torch.empty((m, len(weight[0]), 1), device=x.device, dtype=x.dtype)
        dense_gemm((values.view(m, k, 1), scales.view(torch.float8_e8m0fnu)), weight, out,
                   ab_dtype='float8_e4m3fn', sf_dtype='float8_e8m0fnu', c_dtype='bfloat16', sf_vec_size=32,
                   expected_m=m, mma_tiler_mn=(128, 128), _tile_k_override=64, _split_k_slices_override=1,
                   residual=None if add is None else add.view(m, -1, 1))
        return out.flatten(1), values.view(torch.uint8), rows[0]

    up = project(x, 5120, ws[0])[0]
    separate, act, scale = project(up, 768, ws[1])
    fused = project(up, 768, ws[1], residual)[0]
    assert torch.equal(separate + residual, fused)
    return dict(up=up, act=act, scale=scale, shared=separate, fused=fused)


def block(weights, experts, data, rows):
    live = len(data['ids'])

    def pad(name, fill=0):
        return torch.nn.functional.pad(data[name].cuda(), (0, 0, 0, rows - live), value=fill)

    x = pad('ffn')
    y = routed(experts, x, pad('ids', -1), pad('weights'))
    result = shared(weights, x, y)
    result.update(input=x, ids=data['ids'], weights=data['weights'], routed=y)
    assert all(t[:live].isfinite().all() for t in result.values())
    return {k: t[:live] for k, t in result.items()}


def reduce(part, operation):
    _, _, graph, src, out = operation
    live = len(part)
    src.zero_()[:live].copy_(part)
    out.fill_(torch.nan)
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    assert out.isfinite().all() and not out[live:].count_nonzero()
    return out[:live].cpu()


def compare(rank, case, source, data, weights, experts, ops, expected):
    a, b = [block(weights, experts, data, m) for m in (512, 1536)]
    delta = {k: int((a[k] != b[k]).sum()) for k in a}
    assert not any(delta.values()), (case, rank, source, delta)
    small = reduce(a['shared'] + a['routed'], ops['oneshot'])
    ring = reduce(b['fused'], ops['ring'])
    direct = reduce(b['fused'], ops['direct'])
    if expected:
        observed = dict(a, total=small) if source == 'small' else dict(b, total=ring)
        misses = [k for k, v in expected.items() if fingerprint(observed[k]) != v]
        assert not misses, (case, source, rank, misses)
    shards = [torch.empty_like(small) for _ in range(3)]
    dist.all_gather(shards, a['fused'].cpu())
    x, y, z = shards
    # All live tokens sit in the first third of the 1,536-row ring.
    assert torch.equal(ring, (x + y) + z)
    reference = (x.double() + y.double() + z.double()).bfloat16()
    assert torch.equal(small, direct), (case, source, rank, int((small != direct).sum()))
    assert torch.equal(direct, reference), (case, source, rank, int((direct != reference).sum()))
    changed = ring != small
    if rank == 0:
        print(json.dumps(dict(case=case, source=source, ranks=3, rows=LIVE, local=delta,
                              ring_elements=int(changed.sum()), ring_rows=int(changed.any(1).sum()),
                              direct_elements=int((direct != small).sum()), vs_fp64=int((direct != reference).sum()),
                              total=fingerprint(direct)), separators=(',', ':')), flush=True)
    return small, ring, direct


def worker(rank, url, snapshot, corpus):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3)
    ops = {k: collective(torch.device('cuda', rank), k) for k in ('oneshot', 'ring', 'direct')}
    layer, attn, table = layer0.load(snapshot)
    shard = layer0.rank_weights(layer, rank)
    weights, experts = load(snapshot, rank)
    bias = layer['ffn.gate.bias']
    centered = router.center(bias)
    records = Path(__file__).with_name('expert-capture.jsonl').read_text().splitlines()
    captured = {r['rows']: r['sha256'] for r in map(json.loads, records) if r.get('rank') == rank}
    assert set(captured) == {512, 1536}
    records = Path(__file__).with_name('first-route.jsonl').read_text().splitlines()
    prior = {(r['case'], r['policy']): r for r in map(json.loads, records)}
    cases = sorted(replay_cases(corpus), key=lambda pair: pair[0] != '04-benchmarks')
    tokens = dict(cases)
    if rank == 0:
        model = carry.load(snapshot)
    for case, ids, tail in layer0.tails(layer, attn, table, cases):
        for source in (('small', 'large', 'fixed') if case == '04-benchmarks' else ('fixed',)):
            if source == 'fixed':
                data, _, key, controls = replay(layer, attn, shard, tail, ops['oneshot'], 'fixed', centered)
                _, _, other, wide = replay(layer, attn, shard, tail, ops['direct'], 'fixed', centered)
                record = prior[case, 'fixed']
                assert record['ids'] == ids and record['hashes'] == [key, other] and key == other
                assert all(torch.equal(x, y) for x, y in zip(controls, wide, strict=True))
                expected = None
            else:
                op = ops['oneshot' if source == 'small' else 'ring']
                data, _, _, controls = replay(layer, attn, shard, tail, op, 'control', bias)
                expected = captured[len(op[3])]
            sums = compare(rank, case, source, data, weights, experts, ops, expected)
            if rank == 0:
                result = carry.cross(case, source, tokens[case], data['residual'], controls, sums, model)
                print(json.dumps(dict(case=case, source=source, carry=result), separators=(',', ':')), flush=True)
    dist.barrier()
    for channel, *_ in ops.values():
        channel.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        args = ((Path(folder) / 'group').as_uri(), Path(sys.argv[1]), Path(sys.argv[2]))
        torch.multiprocessing.spawn(worker, args, nprocs=3)
