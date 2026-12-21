"""Test whether width-sensitive KV projections reach the Flash-1214 sparse attention read."""
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from b12x._lib.compile_plan import compile_only_launches
from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
from b12x.attention.dsa_indexer import _mxfp4_preparation as prep, mxfp4
from hyperflare_recipes.components.rotary import CompressedRotary
from safetensors.torch import load_file

from kv_replay import LIVE, START, WIDTHS, difference, digest, forward, load


@lru_cache(maxsize=4)
def selector(rows, parts):
    query = SimpleNamespace(num_q_heads=32, page_size=64, max_q_rows=rows,
                            max_candidates=0, max_page_table_width=8192)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return prep._compile_multiquery_dense(query, 10 if parts == 8 else 11, parts,
                                          {'effective_sms': sms}, specialize_pool_vec_aligned=True)


def index_pool(prefix, index):
    page = prefix.size(1) // 68
    pad = -len(index) % page
    tail = torch.nn.functional.pad(index, (0, 0, 0, pad)).view(-1, page, 68)
    # The graph stores a page of packed keys followed by the page's scales.
    return torch.cat([prefix, torch.cat([tail[:, :, :64].flatten(1), tail[:, :, 64:].flatten(1)], 1)])


def select(d, size, index, coeff):
    pool = index_pool(d['preindex'], index)
    pages = torch.full((1, 8192), -1, device='cuda', dtype=torch.int32)
    pages[0, :len(pool)] = torch.arange(len(pool), device='cuda')
    # The query split at 2,048 is independent of the half-chunk split in attention.
    chunks = [select_block(d, pool, pages, coeff, first, min(size - first, 2048))
              for first in range(0, len(coeff), 2048)]
    if len(chunks) == 1:
        return chunks[0]
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def select_block(d, pool, pages, coeff, first, rows):
    parts = {512: 8, 1024: 2, 1792: 1, 2048: 1}[rows]
    live = min(len(coeff) - first, rows)
    local, merge = selector(rows, parts)
    take = torch.arange(first, first + rows, device='cuda').clamp_max(len(coeff) - 1)
    lengths = d['len'].flatten()[take]
    ids = torch.full((rows, 512), -1, dtype=torch.int32, device='cuda')
    scores = torch.full_like(ids, torch.nan, dtype=torch.float32)
    inputs = dict(q_mxfp4=d['q'][take].view(rows, 32, 64), q_scales=d['scale'][take].view(rows, 32, 4),
                  query_weights=coeff[take], index_k_cache=pool, page_table=pages,
                  cache_lengths=lengths, active_width=d['active'].flatten(), output_indices=ids,
                  output_scores=scores)
    scratch = {k: torch.empty(shape, dtype=dtype, device='cuda')
               for k, (dtype, shape) in mxfp4.multiquery_scratch_shapes(rows, parts).items()
               if k != 'selected_values'}
    args, combine = prep._multiquery_dense_arguments(inputs, scratch, 524288, parts)
    prep.run_compiled(local, (*args, prep.current_cuda_stream()))
    if merge is not None:
        prep.run_compiled(merge, (*combine, prep.current_cuda_stream()))
    assert (ids[:, 0] >= 0).all() and (ids[:, -1] < lengths).all()
    assert (ids[:, 1:] > ids[:, :-1]).all() and scores.isfinite().all()
    return ids[:live], scores[:live]


def attention(d, size, rank, ids, cache):
    # Restore logical positions: 128 sliding-window entries and 512 global entries per query.
    rows = 512 if size == 512 else 1536
    take = torch.arange(rows, device='cuda').clamp_max(LIVE - 1)
    window = torch.nn.functional.pad(d[f'window_{rank}'], (0, 0, 0, size - LIVE))
    local = (take[:, None] + torch.arange(1, 129, device='cuda')).int()
    pool = torch.zeros((94, 18432), device='cuda', dtype=torch.uint8)
    pool[:90] = d['precache']
    pool[90:].view(-1, 288)[:len(cache)] = cache
    values = torch.empty((3, rows, 4096), device='cuda', dtype=torch.float8_e4m3fn)
    scales = torch.empty((3, rows // 128, 32, 32, 4, 4), device='cuda', dtype=torch.uint8)
    args = dict(q=d[f'query_{rank}'][take].view(rows, 24, 512), kv_cache=window.view(1, -1),
                topk_indices=local, sm_scale=512**-.5, page_block_size=len(window), stride_kv_block=window.numel(),
                topk_length=torch.full((rows,), 128, dtype=torch.int32, device='cuda'),
                attn_sink=d[f'sink_{rank}'].flatten(), inv_rope_angles=d[f'angles_{rank}'][take],
                extra_kv_cache=pool, extra_indices=ids[take], extra_page_block_size=64, stride_extra_kv_block=18432,
                extra_topk_length=torch.full((rows,), 512, dtype=torch.int32, device='cuda'),
                out_mxfp8_values=values, out_mxfp8_scale_mma=scales, num_splits=1, split_kv=False, use_pdl=False)
    with compile_only_launches():
        prepared = run_h24_prefill(**args)
    run_h24_prefill(**args, prepared=prepared)
    scale_rows = scales.permute(0, 1, 4, 3, 2, 5).reshape(3, rows, 128)
    return torch.cat((values.view(torch.uint8), scale_rows), 2)[:, :LIVE]


def controls(snapshot, norms, capture):
    cfg = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=cfg), torch.device('cuda:0')).frequencies
    results = {}
    live = Path(__file__).with_name('kv-live.jsonl').read_text().splitlines()
    for record in map(json.loads, live[1:]):
        layer, size = record['layer'], record['source']
        prefix = f'{WIDTHS.index(size)}_{layer}_'
        d = {k.removeprefix(prefix): v for k, v in capture.items() if k.startswith(prefix)}
        for k in d:
            if k in record:
                assert digest(d[k]) == record[k], (layer, size, k)
        norm, weights = norms[prefix + 'norm'], load(snapshot, layer)
        original = forward(norm, weights, size, 'stock', freq)
        for k in ('index', 'cache', 'coeff'):
            if k in original:
                assert torch.equal(original[k], d[k]), (layer, size, k)
        if layer == 20:
            continue
        assert torch.equal(d['len'].flatten(), (START + torch.arange(1, LIVE + 1, device='cuda')) // 2)
        assert d['active'].item() == (START + LIVE) // 2
        ids, scores = select(d, size, d['index'], d['coeff'])
        assert torch.equal(ids, d['ids']) and torch.equal(scores, d['scores']), (
            layer, size, difference(ids, d['ids']), difference(scores, d['scores']))
        for rank in range(3):
            expected = torch.stack([torch.cat((d[f'out{g}_{rank}'], d[f'sc{g}_{rank}']), 1) for g in range(3)])
            out = attention(d, size, rank, ids, d['cache'])
            assert torch.equal(out, expected), (layer, size, rank, int((out != expected).sum()))
            d[f'expected_{rank}'] = expected
        results[layer, size] = d, norm, weights
    assert len(live) == 9 and len(results) == 6
    return results, freq


def replacements(base, ids):
    # Count lost members, not columns shifted by removal early in a sorted list.
    pos = torch.searchsorted(ids, base).clamp_max(511)
    lost = ids.gather(1, pos) != base
    return [int(lost.sum()), int(lost.any(1).sum())]


def reads(d, other, field):
    changed = (d[field] != other[field]).any(1)
    positions = torch.where(changed)[0] + START // 2
    hit = torch.isin(d['ids'], positions)
    return dict(slots=len(positions), selected=int(d['ids'][hit].unique().numel()),
                occurrences=int(hit.sum()), rows=int(hit.any(1).sum()))


def changes(a, b):
    changed = torch.stack([(x != y).sum(dim=(0, 2)) for x, y in zip(a, b, strict=True)])
    return dict(bytes=int(changed.sum()), rank_rows=(changed > 0).sum(1).tolist(),
                rows=int(changed.any(0).sum()), last=bool(changed[:, -1].any()))


def main(snapshot, norms, capture):
    torch.cuda.set_stream(torch.cuda.Stream())
    data, freq = controls(snapshot, load_file(norms, device='cuda:0'), load_file(capture, device='cuda:0'))
    for (layer, size), (d, norm, weights) in data.items():
        alternate = sum(WIDTHS) - size
        peer = data[layer, alternate][0]
        assert all(torch.equal(d[k], peer[k]) for k in ('preindex', 'precache'))
        other = forward(norm, weights, alternate, 'stock', freq)
        record = dict(layer=layer, source=size, live=LIVE, per_query=512,
                      observed=replacements(d['ids'], peer['ids']),
                      index_reads=reads(d, other, 'index'), latent_reads=reads(d, other, 'cache'))
        selected = {}
        for test, index, coeff, width in [('width', d, d, alternate), ('index', other, d, size),
                                         ('coeff', d, other, size), ('both', other, other, size)]:
            ids, scores = select(d, width, index['index'], coeff['coeff'])
            selected[test] = ids
            record[test] = dict(replaced=replacements(d['ids'], ids), scores=difference(d['scores'], scores))
        expected = [d[f'expected_{rank}'] for rank in range(3)]
        for test, positions, cache, width in [('reader_width', d['ids'], d, alternate),
                                             ('positions', selected['both'], d, size), ('latent', d['ids'], other, size),
                                             ('combined', selected['both'], other, size)]:
            out = [attention(d, width, rank, positions, cache['cache']) for rank in range(3)]
            record[test] = changes(expected, out)
        for method in ('blocks', 'fixed'):
            outputs = []
            for width in WIDTHS:
                kv = forward(norm, weights, width, method, freq)
                ids, scores = select(d, width, kv['index'], kv['coeff'])
                out = [attention(d, width, rank, ids, kv['cache']) for rank in range(3)]
                outputs.append((ids, scores, out))
            small, large = outputs
            assert torch.equal(small[0], large[0]) and torch.equal(small[1], large[1])
            record[method] = dict(across_widths=changes(small[2], large[2]), vs_original=changes(expected, small[2]),
                                  replaced=replacements(d['ids'], small[0]))
            assert not record[method]['across_widths']['bytes']
        print(json.dumps(record, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
