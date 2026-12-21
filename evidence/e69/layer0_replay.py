"""Replay the TP3 prefill tail through the first expert decision on one GPU. Pass a local 1214 snapshot."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from b12x._lib.compile_plan import compile_only_launches
from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import pack_fp8_block_scaled_weight_mxfp8
from b12x.norm.mhc import _fused_tf32 as mhc
from b12x.preparation import PreparedCall, prepare_default
from b12x.quantization import mxfp8
from b12x.quantization.mla_norm_mxfp8._kernels import mla_norm_mxfp8_kernel
from hyperflare_recipes.components.rotary import _rotate_grouped
from hyperflare_recipes.recipes.deepseek41.attention import _angles_3_split_kernel
from safetensors import safe_open

from audit_replay import digest
from projection_replay import capture
from router_replay import compare_routes

LIVE = 509
WO = dict(groups=3, group_width=4096, rank=1024, hidden=5120)


def prompts():
    here = Path(__file__).resolve().parent
    rows = map(json.loads, (here / 'graph-scores.jsonl').read_text().splitlines())
    expected = {r['doc']: r['ids_hash'] for r in rows if r.get('arm') == 'native-obs1' and r.get('replicates') == 3}
    docs = [name for name in expected if not name.startswith('new-')]
    assert len(docs) == 8 and '04-benchmarks' in docs
    for doc in docs:
        ids = json.loads((here.parent / 'e52/a/nll/baseline' / f'{doc}.json').read_text())['token_ids']
        assert digest(ids) == expected[doc]
        yield doc, ids
        if doc == '04-benchmarks':
            rng = random.Random(6904)
            for i in range(6):
                a, b = rng.sample(range(len(ids) - LIVE, len(ids) - 1), 2)
                changed = ids.copy()
                changed[a], changed[b] = ids[b], ids[a]
                assert changed != ids
                yield f'swap{i + 1}', changed


def pack(values, scales):
    n, k = values.shape
    w = pack_fp8_block_scaled_weight_mxfp8(values, scales, m=n, k=k, block_size=(32, 32))
    return w.values.view(n, k, 1), w.scale_mma


def rank_weights(layer, rank):
    # Eight groups span three equal physical slices. The last group on rank 2 is padding.
    def take(name, width, dim=0):
        x = layer['attn.' + name]
        y = x.narrow(dim, rank * width, min(width, x.size(dim) - rank * width))
        if y.size(dim) == width:
            return y.contiguous()
        size = list(y.shape)
        size[dim] = width
        pad = y.new_zeros(size)
        if name.endswith('.scale'):
            pad.view(torch.uint8).fill_(127)
        pad.narrow(dim, 0, y.size(dim)).copy_(y)
        return pad

    qb = pack(take('wq_b.weight', 12288), take('wq_b.scale', 384))
    out = wo.pack_weights(take('wo_a.weight', 3072), take('wo_a.scale', 96),
                          take('wo_b.weight', 3072, 1), take('wo_b.scale', 96, 1), block_size=(32, 32), **WO)
    return qb, take('attn_sink', 24), out


def mix(layer, residual, splits, attention=None, previous=None, *, into_attention=False):
    m = len(residual)
    first = attention is None
    name = 'attn' if first or into_attention else 'ffn'
    parts = torch.empty((m, splits, 26), device='cuda')
    pre, post, comb = [torch.empty((m, *shape), device='cuda') for shape in ((4,), (4,), (4, 4))]
    y = torch.empty((m, 5120), device='cuda', dtype=torch.bfloat16)
    if previous is None:
        pre.zero_()[:, 0] = 1
    inputs = {} if first else dict(x=attention, prev_post=previous[1], prev_comb=previous[2])
    common = dict(residual=residual, partials=parts, pre_mix=pre if previous is None else previous[0], y=y,
                  k_splits=splits, lagged=True, use_pdl=False)
    # The suffix and the reconstructed prefix both have 128 rows, but only the suffix uses 160 splits.
    tile, warps = (32, 16) if splits == 160 else (64, 6)

    def run(p=None, f=None):
        a = mhc.partial(**common, **inputs, fn=layer[f'hc_{name}_fn'], out=residual, pre_only=first,
                        tile_m=tile, _prepared=p)
        b = mhc.finalize(**common, scale=layer[f'hc_{name}_scale'], bias=layer[f'hc_{name}_base'],
                         post=post, comb=comb, norm_weight=layer[f'{name}_norm.weight'], pre_out=pre,
                         rms_eps=1e-20, hc_eps=1e-6, norm_eps=1e-20, sinkhorn_iters=20, num_warps=warps, _prepared=f)
        return a, b

    with compile_only_launches():
        prepared = run()
    run(*prepared)
    return y, (pre, post, comb)


def project(lhs, weights, variant, *, preserve_raster=None):
    graph, out, workspace, state = capture(lhs, weights, variant, preserve_raster=preserve_raster)
    out.fill_(torch.nan)
    graph.replay()
    assert out.isfinite().all()
    return out.flatten(1)


def encode(layer, weights, embeddings, positions, splits):
    m = len(embeddings)
    angles = torch.empty((m, 64), device='cuda')
    freq = 1 / 10000 ** (torch.arange(32, device='cuda', dtype=torch.float32) / 32)
    _angles_3_split_kernel[(m,)](positions, freq, freq, angles, torch.empty_like(angles), torch.empty_like(angles), True)
    residual = embeddings[:, None, :].expand(-1, 4, -1).contiguous()
    y, controls = mix(layer, residual, splits)
    low, cache = qkv_inputs(layer, weights, y, angles)
    return residual, controls, angles, low, cache


def qkv_inputs(layer, weights, y, angles, stable=False):
    m = len(y)

    def buffers(k):
        return [torch.empty(shape, dtype=dt, device='cuda') for shape, dt in zip(
            mxfp8.dense_rows_storage_shapes(m, k), (torch.float8_e4m3fn, torch.uint8, torch.uint8))]

    values, rows, scales = buffers(5120)
    mxfp8.quantize_mxfp8_rows_cute(y, values, rows, scales, min_amax=1e-4)
    variant = 'streamk' if not stable and m in (1920, 3840) else 'dp' if m >= 1920 else 'tile128'
    # The signed Stream-K launch groups seven QKV tile columns at 3,840 rows, one at 1,920.
    qkv = project((values.view(m, 5120, 1), scales.view(torch.float8_e8m0fnu)), weights, variant,
                  preserve_raster=True if m == 3840 and not stable else None)
    low, rows, scales = buffers(1280)
    cache = torch.empty((m, 528), dtype=torch.uint8, device='cuda')
    mla_norm_mxfp8_kernel[(m, 2)](
        qkv, layer['attn.q_norm.weight'], layer['attn.kv_norm.weight'], qkv, qkv, low, rows, scales,
        1280, 512, 1e-20, 1e-4, False, False, ANGLES=angles, FUSE_KV_ROPE=True, SPLIT_ANGLES=True,
        WRITE_QBF=False, WRITE_KV_BF16=False, KV_SWA_OUT=cache, QUANTIZE_SWA_KV=True,
        num_warps=8, enable_fp_fusion=False)
    return (low.view(m, 1280, 1), scales.view(torch.float8_e8m0fnu)), cache


def project_query(qb, low, angles, stable):
    m = len(angles)
    variant = ('tile128' if m == 512 else 'dp') if stable or m in (1920, 3840) else 'streamk'
    query = project(low, qb, variant, preserve_raster=True if m == 3072 else None)
    _rotate_grouped[(m, 3)](query, angles, 12288, 512, 448, 24, 1, True, 8, num_warps=1)
    return query


def contribution(rank, query, angles, window, stable, indexed=None):
    _, sink, weights = rank
    m = len(angles)
    indices = (torch.arange(m, device='cuda')[:, None] + torch.arange(1, 129, device='cuda')).int()
    values = torch.empty((3, m, 4096), dtype=torch.float8_e4m3fn, device='cuda')
    scales = torch.empty((3, m // 128, 32, 32, 4, 4), dtype=torch.uint8, device='cuda')
    args = dict(q=query.view(m, 24, 512), kv_cache=window.view(1, -1), topk_indices=indices,
                sm_scale=512**-.5, page_block_size=len(window), stride_kv_block=window.numel(),
                topk_length=torch.full((m,), 128, dtype=torch.int32, device='cuda'), attn_sink=sink,
                inv_rope_angles=angles, out_mxfp8_values=values, out_mxfp8_scale_mma=scales,
                num_splits=1, split_kv=False, use_pdl=False)
    if indexed is not None:
        pool, ids = indexed
        args.update(extra_kv_cache=pool, extra_indices=ids, extra_page_block_size=64,
                    stride_extra_kv_block=18432, extra_topk_length=torch.full((m,), 512, dtype=torch.int32, device='cuda'))
    with compile_only_launches():
        prepared = run_h24_prefill(**args)
    run_h24_prefill(**args, prepared=prepared)
    return project_out(weights, values, scales, stable)


def project_out(weights, values, scales, stable):
    m = values.shape[1]
    inp = wo.MXFP8Rows(values=values.permute(1, 2, 0), scale_rows=None, scale_mma=scales.view(torch.float8_e8m0fnu))
    config = None
    if m in (1024, 1536, 1920):
        # The signed control splits A at 1024, both at 1536 and B at 1920.
        dp, sk = 'v15_241_dp', 'v15_241_sk'
        config = wo.WoProjectionConfig(
            wo_a_tile_k=64, wo_b_tile_k=64, wo_a_mma_tiler_mn=(128, 256), wo_b_mma_tiler_mn=(128, 256),
            wo_a_large_m_unroll=True, wo_b_large_m_unroll=True,
            wo_a_preserve_raster=not stable and m == 1024, wo_b_preserve_raster=True,
            wo_a_prefill_variant=dp if stable or m == 1920 else sk,
            wo_b_prefill_variant=dp if stable or m == 1024 else sk)
    plan = wo.plan(wo.Caps(device=str(values.device), max_tokens=m, **WO), invocation={'operation': 'prequantized'}, override=config)
    out = torch.empty((m, 5120), dtype=torch.bfloat16, device='cuda')

    def call(state):
        spec, = state.scratch_specs()
        buf = torch.empty(spec.shape, dtype=spec.dtype, device='cuda')
        return PreparedCall(run=lambda: state.run_prequantized(x_q=inp, weights=weights, scratch=buf, out=out),
                            output=out, owners=(weights, inp, buf, out))

    prepared = prepare_default(plan.request(name='wo', prepare_call=call))
    call(prepared.state).run()
    return out


def attention_parts(layer, weights, ranks, prefix, embeddings, positions, m, policy):
    splits = 15 if policy == 'control' and m == 1536 else 20
    index = torch.arange(m, device='cuda') % LIVE
    residual, controls, angles, low, kv = encode(layer, weights, embeddings[index], positions[index], splits)
    window = torch.cat((prefix, kv))
    stable = policy == 'fixed'
    parts = [contribution(rank, project_query(rank[0], low, angles, stable), angles, window, stable) for rank in ranks]
    return splits, residual, controls, parts


def reference_sets(layer, y):
    scores = y[:LIVE].double().cpu().numpy() @ layer['ffn.gate.weight'].double().cpu().numpy().T
    scores = np.sqrt(np.logaddexp(0, scores)) + layer['ffn.gate.bias'].double().cpu().numpy()
    assert np.isfinite(scores).all()
    # The native route kernel prefers larger IDs on a tie.
    top = np.argsort(scores, axis=1, kind='stable')[:, -6:]
    return torch.from_numpy(np.sort(top))


def replay(layer, weights, ranks, prefix, embeddings, positions, m, policy):
    splits, residual, controls, parts = attention_parts(layer, weights, ranks, prefix, embeddings, positions, m, policy)
    # The 509 active rows are all in the first 512-row shard of the large ring.
    if policy == 'control' and m == 1536:
        total = (parts[0] + parts[1]) + parts[2]
    else:
        total = (parts[0].float() + parts[1].float() + parts[2].float()).bfloat16()
    y, controls = mix(layer, residual, splits, total, controls)
    return dict(parts=torch.stack(parts)[:, :LIVE], attention=total[:LIVE], residual=residual[:LIVE], ffn=y[:LIVE],
                controls=torch.cat([t[:LIVE].flatten(1) for t in controls], 1), experts=reference_sets(layer, y))


def load_layer(snapshot, index):
    device = f'cuda:{torch.cuda.current_device()}'
    prefix = f'layers.{index}.'
    with safe_open(snapshot / f'model-{index+3:05}-of-00048.safetensors', framework='pt', device=device) as f:
        layer = {s.removeprefix(prefix): f.get_tensor(s) for s in f.keys() if s.startswith(prefix) and
                 s.removeprefix(prefix).startswith(('attn.', 'hc_', 'attn_norm.', 'ffn_norm.', 'ffn.gate.'))}
    weights = pack(*(torch.cat([layer[f'attn.{p}.{s}'] for p in ('wq_a', 'wkv')]) for s in ('weight', 'scale')))
    return layer, weights


def load(snapshot):
    layer, weights = load_layer(snapshot, 0)
    with safe_open(snapshot / 'model-00002-of-00048.safetensors', framework='pt') as f:
        table = f.get_tensor('embed.weight')
    return layer, weights, table


def tails(layer, weights, table, cases):
    for name, ids in cases:
        embeddings = table[ids[-LIVE-128:]].cuda()
        positions = torch.arange(len(ids)-LIVE-128, len(ids), device='cuda')
        prefix = encode(layer, weights, embeddings[:128], positions[:128], 20)[-1]
        yield name, digest(ids), (prefix, embeddings[128:], positions[128:])


def screen(snapshot):
    layer, weights, table = load(snapshot)
    ranks = [rank_weights(layer, i) for i in range(3)]
    for name, fingerprint, tail in tails(layer, weights, table, prompts()):
        for policy in ('control', 'mix_sum', 'fixed'):
            a, b = [replay(layer, weights, ranks, *tail, m, policy) for m in (512, 1536)]
            diff = {k: int((a[k] != b[k]).sum()) for k in a}
            changed = (a['experts'] != b['experts']).any(1).nonzero().flatten().tolist()
            print(json.dumps(dict(case=name, ids=fingerprint, policy=policy, elements=diff, changed_sets=changed)), flush=True)
            if name == '04-benchmarks' and policy == 'control':
                assert changed == [0, 234, 287, 319, 328, 332, 389, 401, 501], 'failed to reproduce live disagreement'
            if policy == 'fixed':
                assert not any(diff.values())
                compare_routes(name, layer, a['ffn'], a['experts'])


if __name__ == '__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        screen(Path(sys.argv[1]))
