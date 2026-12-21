"""Replay the layer 0 → 1 transition on GPU 0 after the three-card expert reduction."""
import hashlib
import json
from pathlib import Path

import torch
from b12x._lib.compile_plan import compile_only_launches
from b12x.norm.hyperconnection import _cute
from b12x.norm.mhc._kernels import _run_mhc_post_launch
from b12x.quantization import mxfp8
from b12x.sequence.engram.geometry import build_compressed_token_map, build_geometry
from b12x.sequence.engram.reference import hash_reference
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

from layer0_replay import LIVE, load_layer, mix, pack, project


def fingerprint(x):
    if x.dtype == torch.bfloat16:
        x = x.masked_fill(x == 0, 0.)  # Plain and fused adds can disagree on the sign of zero.
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def load(snapshot, index=1):
    config = json.loads((snapshot / 'config.json').read_text())['text_config']
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(snapshot / 'tokenizer.json'))
    mapping, size = build_compressed_token_map(tokenizer)
    assert size == config['engram_compressed_vocab_size']
    geometry = build_geometry(layer_ids=config['engram_layer_ids'], base_table_size=config['engram_vocab_size'],
                              compressed_vocab_size=size)
    assert list(geometry.num_embeddings) == config['engram_num_embeddings']
    layer, qkv = load_layer(snapshot, index)
    shard = 47 + config['engram_layer_ids'].index(index)
    with safe_open(snapshot / f'model-{shard:05}-of-00048.safetensors', framework='pt') as f:
        def get(key):
            return f.get_tensor(f'layers.{index}.engram.' + key)

        table, scales = get('embed.weight'), get('embed.scale')
        norm = (get('q_weight').float() * get('k_weight').float()).ravel().cuda()
        w = get('wkv.weight').view(25600, 24, 256)
        s = get('wkv.scale').view(800, 24, 8)
        shards = [pack(w[:, r::3].flatten(1).cuda(), s[:, r::3].flatten(1).cuda()) for r in range(3)]

    def lookup(ids, live=LIVE):
        seq = ids[-live-3:]
        assert len(seq) == live + 3 and max(seq) < 129280  # Only unmasked text rows in this corpus.
        idx = hash_reference(seq, [True] * len(seq), [0, len(seq)], [0], [[-1] * 3], mapping, geometry, index)[3:]
        x = table.view(torch.uint8)[idx].view(table.dtype).float()
        scale = scales.view(torch.uint8)[idx].view(scales.dtype).float()
        return (x * scale.repeat_interleave(32, dim=-1)).bfloat16().cuda()

    return lookup, shards, (norm, layer, qkv)


def quantized(x, weight, variant):
    m, k = x.shape
    values, rows, scales = [torch.empty(shape, dtype=t, device='cuda') for shape, t in zip(
        mxfp8.dense_rows_storage_shapes(m, k), (torch.float8_e4m3fn, torch.uint8, torch.uint8))]
    mxfp8.quantize_mxfp8_rows_cute(x, values, rows, scales, min_amax=1e-4)
    # Stream-K groups five tile columns at 512 rows but one at 1,024 in the signed graphs.
    z = project((values.view(m, k, 1), scales.view(torch.float8_e8m0fnu)), weight, variant,
                preserve_raster=not (m == 1024 and variant == 'streamk') if k == 2048 else None)
    return values.view(torch.uint8), z


def engram(x, shards, rows, variant):
    result = {}
    index = torch.arange(rows, device='cuda') % len(x)
    for r, w in enumerate(shards):
        a = x[:, r::3].flatten(1)
        result[f'lookup{r}'] = a
        result[f'part{r}'] = quantized(a[index], w, variant)[1][:len(x)]
    result['proj'] = sum(result[f'part{r}'].float() for r in range(3)).bfloat16()
    return result


def forward(state, total, projection, rows, splits, weights):
    norm, layer, qkv = weights
    live = len(total)

    def pad(x):
        return torch.nn.functional.pad(x, (0, 0, 0, rows - live))

    out = torch.full((rows, 4, 5120), torch.nan, dtype=torch.bfloat16, device='cuda')
    args = dict(x=pad(total), residual=pad(state['residual']).view_as(out), prev_post=pad(state['post']),
                prev_comb=pad(state['comb'].flatten(1)).view(rows, 4, 4), out=out)
    with compile_only_launches():
        prepared = _run_mhc_post_launch(**args)
    _run_mhc_post_launch(**args, _prepared=prepared)
    carry = out.flatten(1)
    mixed = torch.full_like(carry, torch.nan)
    _cute.engram_mix(carry, pad(projection), norm, torch.arange(rows, device='cuda') < live, mixed,
                     eps=1e-20, streams=4, hidden_size=5120)
    y, (pre, post, comb) = mix(layer, mixed.view_as(out), splits, previous=(pad(state['pre']),))
    fp8, z = quantized(y, qkv, 'tile128')
    output = dict(carry=carry, mixed=mixed, norm=y, pre1=pre, post1=post, comb1=comb.flatten(1), fp8=fp8, qkv=z)
    assert all(t[:live].isfinite().all() for t in output.values())
    return {k: t[:live] for k, t in output.items()}


def cross(case, source, ids, residual, controls, sums, model):
    lookup, shards, weights = model
    pre, post, comb = controls
    state = dict(residual=residual.flatten(1).cuda(), pre=pre, post=post, comb=comb.flatten(1))
    small, ring, direct = [x.cuda() for x in sums]
    x = lookup(ids)
    narrow = engram(x, shards, 512, 'streamk')
    wide = engram(x, shards, 3072, 'dp')
    sk, dp = narrow['proj'], wide['proj']
    base = forward(state, small, sk, 512, 20, weights)
    large = forward(state, ring, dp, 1536, 15, weights)
    if source != 'fixed':
        observed = (dict(state, **narrow, total=small, **base) if source == 'small' else
                    dict(state, **wide, total=ring, **large))
        records = Path(__file__).with_name('carry-capture.jsonl').read_text().splitlines()
        expected = {r['field']: r['hashes'][source == 'large'] for r in map(json.loads, records) if 'field' in r}
        assert observed.keys() == expected.keys()
        misses = [k for k, v in expected.items() if fingerprint(observed[k]) != v]
        assert not misses, (source, misses)

    def diff(a, b):
        changed = a != b
        return [int(changed.sum()), int(changed.any(1).sum())]

    def compare(a, b):
        return {k: diff(a[k], b[k]) for k in a}

    whole = engram(x, shards, 512, 'dp')
    assert all(torch.equal(whole[k], wide[k]) for k in wide), (case, source, 'Engram projection')
    fixed = forward(state, small, whole['proj'], 512, 20, weights)
    aligned = forward(state, direct, dp, 1536, 20, weights)
    assert all(torch.equal(fixed[k], aligned[k]) for k in fixed), (case, source, compare(fixed, aligned))
    return dict(projection=diff(sk, dp), original=compare(base, large),
                ring_only=compare(base, forward(state, ring, sk, 512, 20, weights)),
                projection_only=compare(base, fixed),
                splits_only=compare(base, forward(state, small, sk, 512, 15, weights)),
                aligned=compare(fixed, aligned), qkv=fingerprint(fixed['qkv']))
