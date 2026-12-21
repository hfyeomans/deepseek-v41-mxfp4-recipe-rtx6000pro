"""Chain the E69 509-row tail through both TP3 prefill shapes, stopping at the shared suffix."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from hyperflare_recipes.components.rotary import CompressedRotary
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import carry_replay as carry
import expert_replay as expert
import kv_attention
import kv_replay as kv
import layer0_replay as base
import router_replay as router
from kv_replay import LIVE, START, WIDTHS
from tp3_replay import collective


def extend(x, rows):
    return x[torch.arange(rows, device=x.device) % len(x)]


def enter(layer, prev, rows, splits, engram):
    if engram is not None:
        projection, weights = engram
        result = carry.forward(prev, prev['total'], projection, rows, splits, weights)
        controls = (result['pre1'], result['post1'], result['comb1'].view(-1, 4, 4))
        return result['mixed'].view(-1, 4, 5120), result['norm'], controls
    live = len(prev['residual'])
    residual = extend(prev['residual'], rows).view(rows, 4, 5120)
    inputs = (extend(prev['total'], rows), tuple(extend(prev[k], rows) for k in ('pre', 'post', 'comb'))) if 'total' in prev else ()
    norm, controls = base.mix(layer, residual, splits, *inputs, into_attention=True)
    return residual[:live], norm[:live], tuple(t[:live] for t in controls)


def select(layer, low, angles, data, capture, fixed):
    size = len(angles)
    live = len(data['norm'])
    prefix = capture['precache']
    start = 128 * len(prefix)
    weight = base.pack(*(layer[f'attn.indexer.wq_b.{s}'] for s in ('weight', 'scale')))
    mode = 'tile128' if size == 512 else 'streamk' if size == 3072 and not fixed else 'dp'
    # The signed 3,072-row indexer groups eight tile columns, not the standalone kernel's one.
    query = base.project(low, weight, mode, preserve_raster=True if mode == 'streamk' else None).view(size, 32, 128)
    packed = torch.empty((size, 32, 64), device='cuda', dtype=torch.uint8)
    scales = torch.empty((size, 32, 4), device='cuda', dtype=torch.uint8)
    kv_attention.mxfp4._quantize_q_mxfp4(query, angles=angles, q_mxfp4=packed, q_scales=scales, launcher=None)
    inputs = dict(q=packed[:live].flatten(1), scale=scales[:live].flatten(1), preindex=capture['preindex'],
                  len=(torch.arange(start + 1, start + live + 1, device='cuda', dtype=torch.int32) // 2),
                  active=torch.tensor([(start + live) // 2], dtype=torch.int32, device='cuda'))
    ids, scores = kv_attention.select(inputs, size, data['index'], data['coeff'])
    if not fixed and 'q' in capture:
        for k, x in dict(inputs, coeff=data['coeff'], ids=ids, scores=scores).items():
            assert torch.equal(x.flatten(), capture[k].flatten()), (size, k, int((x.flatten() != capture[k].flatten()).sum()))
    pool = prefix.new_zeros((len(prefix) + (live + 127) // 128, 18432))
    pool[:len(prefix)] = prefix
    pool[len(prefix):].view(-1, 288)[:live // 2] = data['cache']
    return pool, ids, scores


def step(index, params, prev, size, fixed, op, engram, window, freq, captures, start=START):
    layer, qkv, shard, experts, writer = params
    live = len(prev['residual'])
    rows = len(op[3])
    assert live <= rows or live == size == 2 * rows
    # The Engram-to-KV mix and suffix handoff span both halves. The FFN mix runs per half.
    entry_rows = size if index == 20 or (engram is not None and writer is not None) else rows
    splits = {512: 20, 1024: 10, 1536: 15, 1920: 15, 3072: 15, 3840: 9}
    residual, norm, controls = enter(layer, prev, max(live, entry_rows), 20 if fixed else splits[entry_rows], engram)
    marks = dict(norm=norm, residual=residual, pre=controls[0], post=controls[1], comb=controls[2])
    indexed = prev.get('indexed')
    if writer is not None:
        assert start == len(captures['precache']) * 128
        data = kv.forward(norm, writer, size, 'fixed' if fixed else 'stock', freq, start)
        if not fixed and 'norm' in captures:
            for k in ('norm', 'index', 'cache'):
                assert torch.equal(data[k], captures[k]), (index, size, k, kv.difference(data[k], captures[k]))
        marks.update(index=data['index'], cache=data['cache'])
        if index == 20:
            return {}, marks
    m = size if writer is not None else max(live, rows)
    angles = [torch.empty((m, 64), device='cuda') for _ in range(3)]
    base._angles_3_split_kernel[(m,)](torch.arange(start, start + m, device='cuda'), freq[False], freq[True],
                                       *angles, True, num_warps=1)
    angles = angles[int(index >= 2)]
    if writer is not None:
        low, new = base.qkv_inputs(layer, qkv, extend(norm, m), angles, fixed)
        query = base.project_query(shard[0], low, angles, fixed)
        pool, ids, scores = select(layer, low, angles, data, captures, fixed)
        indexed = pool, ids
        marks.update(selected=ids, scores=scores)

    halves = []
    for first in range(0, live, rows):
        sl = slice(first, first + rows)
        if writer is None:
            low, local = base.qkv_inputs(layer, qkv, extend(norm[sl], rows), angles[sl], fixed)
            q = base.project_query(shard[0], low, angles[sl], fixed)
        else:
            q, local = query[sl], new[sl]
        selected = None if indexed is None else (indexed[0], extend(indexed[1][sl], rows))
        part = base.contribution(shard, q, angles[sl], torch.cat((window, local)), fixed, selected)
        count = len(residual[sl])
        attn = expert.reduce(part[:count], op).cuda()
        halves.append(feed_forward(layer, experts, op, fixed, 20 if fixed else splits[rows],
                                   attn, residual[sl], tuple(t[sl] for t in controls)))
        window = local[:count][-128:].clone()
    block = halves[0] if len(halves) == 1 else {k: torch.cat([h[k] for h in halves]) for k in halves[0]}
    marks.update(block)
    state = {k.removeprefix('next_'): t for k, t in block.items() if k.startswith('next_')}
    return dict(state, indexed=indexed, window=window), marks


def feed_forward(layer, experts, op, fixed, splits, attn, residual, controls):
    rows, live = len(op[3]), len(attn)
    residual = extend(residual, rows)
    x, controls = base.mix(layer, residual, splits, extend(attn, rows), tuple(extend(t, rows) for t in controls))
    logits = torch.empty((rows, 384), device='cuda')
    scratch = torch.empty((5, rows, 384), device='cuda') if fixed else None
    router.project(x, layer['ffn.gate.weight'], logits, scratch)
    bias = layer['ffn.gate.bias']
    route = router.select(logits, router.center(bias) if fixed else bias, slice(live))
    out = expert.block(*experts, dict(route, ffn=x[:live]), rows)
    total = expert.reduce(out['fused'], op).cuda()
    return dict(attention=attn, ffn=x[:live], **route, next_residual=residual[:live].flatten(1), next_total=total,
                next_pre=controls[0][:live], next_post=controls[1][:live], next_comb=controls[2][:live])


def check(marks):
    fingerprint = hashlib.sha256()
    for tensor in marks.values():
        assert tensor.isfinite().all()
        fingerprint.update(bytes.fromhex(carry.fingerprint(tensor)))
    copies = [None] * 3
    dist.all_gather_object(copies, fingerprint.hexdigest())
    assert len(set(copies)) == 1, copies
    return copies[0]


def worker(rank, url, snapshot, routes, norms, live, destination):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3)
    device = torch.device('cuda', rank)
    ops = {k: collective(device, k) for k in ('oneshot', 'ring', 'direct')}
    cfg = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=cfg), device).frequencies
    original = '04-benchmarks'
    cases = {name: ids for name, ids in base.prompts() if name == original or name.startswith('swap')}
    tokens = cases[original]
    # Expert IDs and selected attention positions have the same field names in the two captures.
    routing = load_file(routes)
    saved = load_file(norms, device=str(device)) | load_file(live, device=str(device))
    assert len(tokens) == START + LIVE and tokens[START:] == routing['ids'].tolist()
    assert len(cases) == 7 and all(ids[:START] == tokens[:START] for ids in cases.values())
    for i in range(2):
        for layer in cfg['kv_source_layer_ids']:
            assert f'{i}_{layer}_norm' in saved and (layer == 20 or f'{i}_{layer}_q' in saved)
            for field in ('precache', 'preindex'):
                assert torch.equal(saved[f'0_{layer}_{field}'], saved[f'1_{layer}_{field}'])
    windows = routing['windows'].to(device)
    states = {}
    with safe_open(snapshot / 'model-00002-of-00048.safetensors', framework='pt') as f:
        table = f.get_tensor('embed.weight')
        for name, ids in cases.items():
            emb = table[ids[START:]].cuda()
            for fixed in (False, True):
                for size in WIDTHS:
                    states[name, fixed, size] = dict(residual=emb[:, None].expand(-1, 4, -1).contiguous())
    for index in range(21):
        layer, qkv = base.load_layer(snapshot, index)
        experts = expert.load(snapshot, rank, index) if index < 20 else None
        writer = kv.load(snapshot, index) if index in cfg['kv_source_layer_ids'] else None
        params = layer, qkv, base.rank_weights(layer, rank), experts, writer
        if index in cfg['engram_layer_ids']:
            lookup, shards, weights = carry.load(snapshot, index)
            lookups = {name: lookup(ids) for name, ids in cases.items()}
        for name, fixed in [(name, fixed) for fixed in (False, True) for name in cases]:
            marks, hashes = [], []
            for i, size in enumerate(WIDTHS):
                prefix = f'{i}_{index}_'
                captures = {k.removeprefix(prefix): t for k, t in saved.items() if k.startswith(prefix)}
                if name != original:
                    # Only the incoming pages are shared. Start h checks the swaps at the suffix.
                    captures = {k: t for k, t in captures.items() if k in ('precache', 'preindex')}
                op = ops['oneshot' if i == 0 else 'direct' if fixed else 'ring']
                engram = None
                if index in cfg['engram_layer_ids']:
                    variant = 'dp' if fixed or i else 'streamk'
                    engram = carry.engram(lookups[name], shards, size, variant)['proj'], weights
                state, result = step(index, params, states[name, fixed, size], size, fixed, op, engram,
                                     windows[index], freq, captures)
                if name == original and not fixed and index < 20:
                    for k in ('logits', 'ids', 'weights'):
                        ref = routing[prefix + k]
                        assert torch.equal(result[k], ref), (index, size, k, kv.difference(result[k], ref))
                states[name, fixed, size] = state
                marks.append(result)
                hashes.append(check(result))
                if index == 20 and rank == 0:
                    data = {k: t.contiguous().cpu() for k, t in result.items()}
                    save_file(data, destination / f'{name}-{size}-{int(fixed)}.safetensors',
                              metadata={'input': base.digest(cases[name]), 'handoff': hashes[-1]})
            a, b = marks
            delta = {k: int((a[k] != b[k]).sum()) for k in a}
            sets = int((a['ids'].sort().values != b['ids'].sort().values).any(1).sum()) if index < 20 else None
            if rank == 0 and name == original:
                print(json.dumps(dict(layer=index, fixed=fixed, hashes=hashes, different=delta, sets=sets),
                                 separators=(',', ':')), flush=True)
            if fixed:
                assert not any(delta.values()) and hashes[0] == hashes[1], (name, index, delta)
    dist.barrier()
    for channel, *_ in ops.values():
        channel.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        args = ((Path(directory) / 'group').as_uri(), *map(Path, sys.argv[1:]))
        torch.multiprocessing.spawn(worker, args, nprocs=3)
