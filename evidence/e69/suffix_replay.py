"""Finish the two E69 prefill replays from computed handoffs. Live suffix captures are checks only."""
import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from b12x._lib.dense_gemm.execution import dense_gemm
from b12x._lib.quant.mxfp8_rows import swiglu_quantize_mxfp8_rows_cute
from b12x.attention._shared.mla.kv_cache import _compressed_cache_writer_launch
from b12x.attention.dsa_indexer import _mxfp4_preparation as prep, hierarchical_fused, mxfp4
from b12x.comm import pcie
from b12x.gemm import bf16_gemv
from b12x.norm.mhc._kernels import _run_mhc_post_launch
from b12x.preparation import PreparedCall, prepare_default
from hyperflare_recipes.components.rotary import CompressedRotary, _angles
from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize
from safetensors import safe_open
from safetensors.torch import load_file

import expert_replay as expert
import layer0_replay as base
import router_replay as router
from kv_attention import index_pool
from kv_replay import LIVE, START, WIDTHS, digest, product
from late_replay import prepare_selector
from tail_replay import check
from tp3_reduce import capture

ROWS, END = 128, START + LIVE


def buffers(k):
    return [torch.empty(shape, dtype=dt, device='cuda') for shape, dt in zip(
        base.mxfp8.dense_rows_storage_shapes(ROWS, k), (torch.float8_e4m3fn, torch.uint8, torch.uint8))]


def dense(lhs, weights, split=1, **kwargs):
    output = torch.empty((ROWS, len(weights[0]), 1), device='cuda', dtype=torch.bfloat16)
    dense_gemm(lhs, weights, output, ab_dtype='float8_e4m3fn', sf_dtype='float8_e8m0fnu', c_dtype='bfloat16',
               sf_vec_size=32, expected_m=ROWS, mma_tiler_mn=(128, 128), _tile_k_override=64,
               _split_k_slices_override=split, allow_bf16_atomic_reduction=False, **kwargs)
    return output.flatten(1)


def encode(x, weights):
    a, rows, scales = buffers(5120)
    base.mxfp8.quantize_mxfp8_rows_cute(x, a, rows, scales, min_amax=1e-4)
    return dense((a.view(ROWS, 5120, 1), scales.view(torch.float8_e8m0fnu)), weights, 2)


def pools(prefix, data):
    # Only the final 128 queries survive, but all earlier global keys remain visible.
    index = index_pool(prefix[0], data['index'])
    cache = prefix[1].new_zeros((len(index), 36864))
    cache[:len(prefix[1])] = prefix[1]
    cache[len(prefix[1]):].view(-1, 288)[:len(data['cache'])] = data['cache']
    return index, cache


@lru_cache(maxsize=1)
def hierarchy():
    query = SimpleNamespace(num_q_heads=32, page_size=128, max_q_rows=ROWS, max_candidates=0, max_page_table_width=8192)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return prep._compile_multiquery_hierarchical(query, 8, 11, {'effective_sms': sms}, specialize_pool_vec_aligned=True)


def select(layer, low, norm, angles, index, candidates, end):
    weights = base.pack(*(layer[f'attn.indexer.wq_b.{s}'] for s in ('weight', 'scale')))
    iq = dense(low, weights).view(ROWS, 32, 128)
    q = torch.empty((ROWS, 32, 64), device='cuda', dtype=torch.uint8)
    scale = torch.empty((ROWS, 32, 4), device='cuda', dtype=torch.uint8)
    mxfp4._quantize_q_mxfp4(iq, angles=angles, q_mxfp4=q, q_scales=scale, launcher=None)
    coeff = product(norm, layer['attn.indexer.weights_proj.weight'], torch.bfloat16, 'stock')
    pages = torch.full((1, 8192), -1, dtype=torch.int32, device='cuda')
    pages[0, :len(index)] = torch.arange(len(index), device='cuda')
    lengths = torch.arange(end - ROWS + 1, end + 1, dtype=torch.int32, device='cuda')
    ids = torch.full((ROWS, 512), -1, device='cuda', dtype=torch.int32)
    scores = torch.full_like(ids, torch.nan, dtype=torch.float32)
    args = dict(q_mxfp4=q, q_scales=scale, query_weights=coeff, index_k_cache=index, page_table=pages,
                cache_lengths=lengths, active_width=lengths[-1:].clone(), output_indices=ids, output_scores=scores)
    if candidates is None:
        c = torch.full((ROWS, 16384), -2, device='cuda', dtype=torch.int32)
        n = torch.empty_like(lengths)
        local, merge = hierarchy()
        scratch = {k: torch.empty(shape, device='cuda', dtype=dt) for k, (dt, shape) in
                   hierarchical_fused.multiquery_hierarchical_scratch_shapes(ROWS, 11, 131072).items()}
        args.update(candidate_output=c, candidate_output_lengths=n)
        a, b = prep._multiquery_hierarchical_arguments(args, scratch, 1048576, 11)
        prep.run_compiled(local, (*a, prep.current_cuda_stream()))
        prep.run_compiled(merge, (*b, prep.current_cuda_stream()))
        visible = torch.arange(16384, device='cuda')[None]
        assert torch.equal(n, lengths) and torch.equal(c, torch.where(visible < n[:, None], visible, -1))
        candidates = c, n
    else:
        args.update(candidate_indices=candidates[0], candidate_lengths=candidates[1])
        prepare_selector(1, args).run()
    assert (ids[:, 0] >= 0).all() and (ids[:, -1] < lengths).all() and (ids.diff() > 0).all()
    return candidates, dict(q=q, scale=scale, coeff=coeff, selected=ids, scores=scores)


def attend(shard, low, angles, new, cache, selected):
    qb, sink, weights = shard
    q = dense(low, qb, rope_cos_sin=angles, rope_head_dim=512, rope_dim=64, rope_split=True)
    # Absolute rotary positions, fresh local window. The first row sees just itself locally.
    window = torch.zeros((1, 256 * 528), dtype=torch.uint8, device='cuda')
    slots = torch.arange(128, 256, device='cuda')
    kernel, params, spec = _compressed_cache_writer_launch(new, window, slots, 256, 'swa', 'deepseek_v41')
    prep.run_compiled(prep.b12x_compile(kernel, *params, compile_spec=spec), params)
    counts = torch.arange(1, ROWS + 1, dtype=torch.int32, device='cuda')
    indices = torch.where(torch.arange(ROWS, device='cuda') < counts[:, None], slots, -1).int()
    values = torch.empty((3, ROWS, 4096), device='cuda', dtype=torch.float8_e4m3fn)
    scales = torch.empty((3, 1, 32, 32, 4, 4), device='cuda', dtype=torch.uint8)
    args = dict(q=q.view(ROWS, 24, 512), kv_cache=window, topk_indices=indices, sm_scale=512**-.5,
                page_block_size=256, stride_kv_block=window.numel(), topk_length=counts, attn_sink=sink,
                inv_rope_angles=angles, out_mxfp8_values=values, out_mxfp8_scale_mma=scales,
                extra_kv_cache=cache, extra_indices=selected, extra_page_block_size=128, stride_extra_kv_block=36864,
                extra_topk_length=torch.full_like(counts, 512), num_splits=4, split_kv=True, use_pdl=False,
                mid_out=torch.empty((ROWS, 24, 4, 512), device='cuda', dtype=torch.bfloat16),
                mid_lse=torch.empty((ROWS, 24, 4), device='cuda'))
    with base.compile_only_launches():
        prepared = base.run_h24_prefill(**args)
    base.run_h24_prefill(**args, prepared=prepared)
    out = base.project_out(weights, values, scales, False)
    return dict(query=q, value=values.view(torch.uint8), scales=scales, wo=out)


def collective(device, fused):
    src = torch.zeros((ROWS, 5120), device=device, dtype=torch.bfloat16)
    add = torch.zeros_like(src) if fused else None
    rows = torch.tensor([ROWS], device=device, dtype=torch.int32)
    result = torch.empty_like(src)
    channel = pcie.AllReduce.from_exchange_group(exchange_group=dist.group.WORLD, device=device, single_channel=True,
                                                max_size=src.nbytes, eager_buffer_bytes=src.nbytes)
    plan = channel.plan(src, out=result, has_addend=fused, has_live_rows=True)

    def prepare(state):
        state.bind_input(src)
        return PreparedCall(run=lambda: state.run_plain(src, result, addend=add, live_rows=rows), output=result)

    prepare_default(plan.request(name='ffn' if fused else 'attention', prepare_call=prepare))
    graph = capture(channel, lambda: channel.all_reduce(src, plan=plan, out=result, addend=add, live_rows=rows))

    def reduce(x, extra=None):
        src.copy_(x)
        rows.fill_(len(x))
        if fused:
            add.copy_(extra)
        result.fill_(torch.nan)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        return result.clone()

    return channel, reduce


def step(i, params, state, angles, reductions, end=END):
    layer, qkv, shard, (shared, experts) = params
    residual, controls = state['residual'], state['controls']
    if i == 20:
        norm = state.pop('norm')
    else:
        norm, controls = base.mix(layer, residual, 160, state['total'], controls, into_attention=True)
    raw = encode(norm, qkv)
    low, rows, scales = buffers(1280)
    new = torch.empty((ROWS, 512), device='cuda', dtype=torch.bfloat16)
    base.mla_norm_mxfp8_kernel[(ROWS, 2)](
        raw, layer['attn.q_norm.weight'], layer['attn.kv_norm.weight'], raw, new, low, rows, scales,
        1280, 512, 1e-20, 1e-4, False, False, ANGLES=angles, FUSE_KV_ROPE=True, SPLIT_ANGLES=True,
        WRITE_QBF=False, WRITE_KV_BF16=True, num_warps=8, enable_fp_fusion=False)
    marks = dict(norm=norm, qkv=raw, angles=angles, low=low.view(torch.uint8))
    lhs = low.view(ROWS, 1280, 1), scales.view(torch.float8_e8m0fnu)
    if i % 4 == 0:
        state['candidates'], selection = select(layer, lhs, norm, angles, state['index'], state.get('candidates'), end)
        state['selected'] = selection['selected']
        marks.update(selection)
    local = attend(shard, lhs, angles, new, state['cache'], state['selected'])
    attention = reductions[0](local['wo'])
    x, controls = base.mix(layer, residual, 160, attention, controls)
    logits = torch.empty((ROWS, 384), device='cuda')
    router.project(x, layer['ffn.gate.weight'], logits, None)
    routing = router.select(logits, layer['ffn.gate.bias'], slice(ROWS))
    routed = expert.routed(experts, x, routing['ids'].cuda(), routing['weights'].cuda())
    up = encode(x, shared[0])
    act, rows, scales = buffers(768)
    swiglu_quantize_mxfp8_rows_cute(up, act, rows, scales, limit=10., min_amax=1e-4)
    down = dense((act.view(ROWS, 768, 1), scales.view(torch.float8_e8m0fnu)), shared[1])
    local.update(up=up, activation=act.view(torch.uint8))
    total = reductions[1](routed, down)
    state.update(controls=controls, total=total)
    marks.update(attention=attention, ffn=x, nextres=residual, nextpre=controls[0], nextpost=controls[1],
                 nextcomb=controls[2], total=total, **routing)
    return marks, local


def head(state, norm, weight, eps):
    residual = state['residual']
    pre, post, comb = state['controls']
    args = dict(x=state['total'], residual=residual, prev_post=post, prev_comb=comb, out=torch.empty_like(residual))
    with base.compile_only_launches():
        prepared = _run_mhc_post_launch(**args)
    _run_mhc_post_launch(**args, _prepared=prepared)
    sample = torch.tensor([ROWS - 1], device='cuda')
    hidden = _collapse_and_normalize(args['out'], pre, norm, eps, samples=sample)
    out = torch.full((1, len(weight)), torch.nan, device='cuda')
    plan = bf16_gemv.plan(bf16_gemv.query_from_call(hidden, weight, out=out))

    def call(prepared):
        return PreparedCall(run=lambda: prepared.run(hidden, weight, out=out), output=out, owners=(hidden, weight, out))

    prepared = prepare_default(plan.request(name='head', prepare_call=call))
    call(prepared.state).run()
    parts = [torch.empty(out.shape) for _ in range(3)]
    dist.all_gather(parts, out.cpu())
    return hidden, out, torch.cat(parts, 1)


def verify(captured, key, x):
    ref = captured[key]
    if x.dtype != ref.dtype or not torch.equal(x.reshape_as(ref).cpu(), ref):
        raise AssertionError((key, x.dtype, ref.dtype, int((x.reshape_as(ref).cpu() != ref).sum())))


def head_weights(snapshot, rank):
    with safe_open(snapshot / 'model-00043-of-00048.safetensors', framework='pt') as f:
        norm = f.get_tensor('norm.weight').cuda()
        weights = f.get_tensor('head.weight')
        assert len(weights) == 129280
        shard = weights[rank * 43136:(rank + 1) * 43136]
        return norm, torch.nn.functional.pad(shard, (0, 0, 0, 43136 - len(shard))).cuda()


def worker(rank, url, snapshot, incoming, handoffs, captures):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3)
    device = torch.device('cuda', rank)
    channels, reductions = zip(collective(device, False), collective(device, True))
    cfg = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=cfg), device).frequencies
    angles = torch.empty((ROWS, 64), device='cuda')
    _angles[(ROWS,)](torch.arange(END - ROWS, END, device='cuda'), freq[True], angles, True)
    with safe_open(incoming, framework='pt', device=str(device)) as f:
        prefix = [f.get_tensor('0_20_' + k) for k in ('preindex', 'precache')]
    norm, weight = head_weights(snapshot, rank)
    assert cfg['vocab_size'] == 129280
    live = [json.loads(line) for line in Path(__file__).with_name('suffix-live.jsonl').read_text().splitlines()]
    manifest = {(r['case'], r['width']): r for r in live if 'width' in r}
    cases = {name: base.digest(ids) for name, ids in base.prompts() if name == '04-benchmarks' or name.startswith('swap')}
    assert len(cases) == 7 and len(manifest) == 14
    observed = {(name, w): load_file(captures / f'{name}-{w}.safetensors') for name, w in manifest}
    for fixed in (False, True):
        states, hashes = {}, {}
        for name, w in manifest:
            path = handoffs / f'{name}-{w}-{int(fixed)}.safetensors'
            with safe_open(path, framework='pt', device=str(device)) as f:
                assert f.metadata()['input'] == cases[name] == manifest[name, w]['ids']
                data = {k: f.get_tensor(k) for k in ('norm', 'residual', 'pre', 'post', 'comb', 'index', 'cache')}
                start = check(data)
                assert start == f.metadata()['handoff']
            if not fixed:
                for k in ('index', 'cache'):
                    verify(observed[name, w], '20_' + k, data[k])
            index, cache = pools(prefix, data)
            states[name, w] = dict(norm=data['norm'][-ROWS:], residual=data['residual'][-ROWS:].clone(),
                                   controls=tuple(data[k][-ROWS:] for k in ('pre', 'post', 'comb')),
                                   index=index, cache=cache)
            hashes[name, w] = [start]
        for i in range(20, 40):
            layer, qkv = base.load_layer(snapshot, i)
            params = layer, qkv, base.rank_weights(layer, rank), expert.load(snapshot, rank, i)
            for name in cases:
                for w in WIDTHS:
                    marks, local = step(i, params, states[name, w], angles, reductions)
                    if not fixed:
                        ref = observed[name, w]
                        for k, x in marks.items():
                            if f'{i}_{k}' in ref:
                                verify(ref, f'{i}_{k}', x)
                        if i == 20:
                            for k, x in local.items():
                                verify(ref, f'20_{k}_{rank}', x)
                    hashes[name, w].append(check(marks))
                if fixed:
                    assert hashes[name, 512] == hashes[name, 3072], (name, i)
        for name in cases:
            outputs = []
            for w in WIDTHS:
                hidden, shard, full = head(states[name, w], norm, weight, cfg['rms_norm_eps'])
                assert not full[:, cfg['vocab_size']:].count_nonzero()
                vocab = full[:, :cfg['vocab_size']]
                signature = check(dict(hidden=hidden, vocab=vocab))
                if not fixed:
                    ref = observed[name, w]
                    verify(ref, 'hidden', hidden)
                    verify(ref, f'head_{rank}', shard)
                    verify(ref, 'vocab', vocab)
                    assert digest(vocab) == manifest[name, w]['vocab']
                outputs.append(vocab)
                if rank == 0:
                    top, ids = vocab[0].double().topk(4)
                    print(json.dumps(dict(case=name, width=w, fixed=fixed, input=cases[name], handoff=hashes[name, w][0],
                                          layer39=hashes[name, w][-1], head=signature, vocab=digest(vocab),
                                          top=ids.tolist(), gap=float(top[0] - top[1])), separators=(',', ':')), flush=True)
            if fixed:
                assert torch.equal(*outputs), name
            else:
                assert all(a == manifest[name, w]['winner'] for a, w in zip([int(t.argmax()) for t in outputs], WIDTHS))
                assert (outputs[0] != outputs[1]).all()
    dist.barrier()
    for channel in channels:
        channel.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        args = ((Path(directory) / 'group').as_uri(), *map(Path, sys.argv[1:]))
        torch.multiprocessing.spawn(worker, args, nprocs=3)
