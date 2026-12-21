"""Cross the two captured E69 normalization inputs at each global KV source on GPU 0."""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from b12x.attention import mla_compress
from b12x.preparation import PreparedCall, prepare_default
from hyperflare_recipes.components.rotary import CompressedRotary
from hyperflare_recipes.recipes.deepseek41.attention import _angles_3_split_kernel, _index_norm_rotate_quant_and_cache
from safetensors import safe_open
from safetensors.torch import load_file

from engram_replay import measure
from router_replay import project

LIVE, START = 509, 11520
WIDTHS = (512, 3072)


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def load(snapshot, layer):
    prefix = f'layers.{layer}.attn.'
    files = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(snapshot / files[prefix + 'compressor.wkv.weight'], framework='pt',
                   device=f'cuda:{torch.cuda.current_device()}') as f:
        def tensor(name):
            return f.get_tensor(prefix + name + '.weight')

        weights = dict(value=tensor('compressor.wkv'), key=tensor('indexer.wk'),
                       norm=tensor('compressor.norm').float(), key_norm=tensor('indexer.k_norm'))
        if layer != 20:
            weights.update(gate=tensor('compressor.wgate'), coeff=tensor('indexer.weights_proj'))
        return weights


@triton.jit
def _key(x, weight, out):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0., tl.float32)
    for t in range(0, 512, 64):
        k = t + tl.arange(0, 64)
        a = tl.load(x + i[:, None] * 512 + k[None, :])
        b = tl.load(weight + j[:, None] * 512 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out + i[:, None] * 128 + j[None, :], acc)


def product(x, w, dtype, method, *, times=None):
    rows, cols = len(x), len(w)
    assert rows % 128 == 0 and x.is_contiguous() and w.is_contiguous()
    assert x.dtype == w.dtype == torch.bfloat16 and x.shape[1] == w.shape[1]
    out = torch.empty((rows, cols), device='cuda', dtype=dtype)
    scale = 1 / 64 if cols == 32 else 1.
    parts = None
    if method == 'fixed' and cols != 128:
        parts = torch.empty((5, rows, cols), device='cuda', dtype=torch.float32)

    def run():
        if method == 'fixed' and cols == 128:
            assert w.shape == (128, 512)
            _key[rows // 32, 4](x, w, out, num_warps=1)
        elif method == 'blocks':
            assert rows % 512 == 0
            for a, b in zip(x.split(512), out.split(512), strict=True):
                project(a, w, b, None, scale)
        else:
            project(x, w, out, parts, scale)

    run()
    if times is not None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run()
        expected = out.clone()
        out.fill_(torch.nan)
        graph.replay()
        assert torch.equal(out, expected)
        times.append(measure(graph))
    return out


@lru_cache(maxsize=8)
def compressor(rows, ratio, live, start):
    caps = mla_compress.Caps(device=f'cuda:{torch.cuda.current_device()}', max_tokens=rows, max_requests=1,
                             max_states=1, ratio=ratio)
    plan = mla_compress.plan(caps)
    args = dict(query_start_loc=torch.tensor([0, live], device='cuda', dtype=torch.int32),
                positions=torch.tensor([start], device='cuda'), state_ids=torch.tensor([0], device='cuda'),
                live_counts=torch.tensor([live, 1], device='cuda', dtype=torch.int32),
                destination_slots=torch.arange(rows, device='cuda') // ratio,
                emitted=torch.empty(rows, device='cuda', dtype=torch.bool),
                emitted_slots=torch.empty(rows, device='cuda', dtype=torch.int64),
                out=torch.empty((rows, 512), device='cuda', dtype=torch.bfloat16))
    if ratio == 2:
        args.update(pending_values=torch.zeros((1, 512), device='cuda'), pending_gates=torch.zeros((1, 512), device='cuda'),
                    pending_position=torch.tensor([-1], device='cuda'))

    def bind(state, value, gate, weight):
        return state.bind(values=value, gates=gate, weight=weight, **args)

    def prepare(state):
        value = torch.zeros((rows, 512), device='cuda', dtype=torch.float32 if ratio == 2 else torch.bfloat16)
        binding = bind(state, value, torch.zeros_like(value) if ratio == 2 else None, torch.ones(512, device='cuda'))
        return PreparedCall(run=lambda: state.run(binding), owners=(binding,))

    state = prepare_default(plan.request(name='compress', prepare_call=prepare)).state

    def run(value, gate, weight):
        if ratio == 2:
            args['pending_position'].fill_(-1)
        latent, emitted, slots = state.run(bind(state, value, gate, weight))
        i = torch.arange(rows, device='cuda')
        valid = (i < live) & ((i + 1) % ratio == 0)
        assert torch.equal(emitted, valid) and torch.equal(slots, torch.where(valid, i // ratio, -1))
        return latent.clone(), slots.clone()

    return run


def forward(x, weights, rows, method, frequencies, start=START):
    ratio = 2 if 'gate' in weights else 1
    live = len(x)
    assert start % 128 == 0 and 0 < live <= rows
    data = dict(norm=torch.nn.functional.pad(x, (0, 0, 0, rows - live)))
    for role in ('gate', 'coeff', 'value'):
        if role in weights:
            dtype = torch.float32 if ratio == 2 and role != 'coeff' else torch.bfloat16
            data[role] = product(data['norm'], weights[role], dtype, method)
    latent, slots = compressor(rows, ratio, live, start)(data['value'], data.get('gate'), weights['norm'])
    data['latent'] = latent
    data['key'] = product(latent, weights['key'], torch.bfloat16, method)

    # Rebase the tail onto private pages. Only emitted slots are visible to attention.
    pages = (live + 127) // 128
    count = live // ratio
    page = 128 // ratio
    angles = [torch.empty((rows, 64), device='cuda') for _ in range(3)]
    _angles_3_split_kernel[(rows,)](torch.arange(start, start + rows, device='cuda'),
                                    frequencies[False], frequencies[True], *angles, True, num_warps=1)
    index = torch.zeros((pages, page * 68), device='cuda', dtype=torch.uint8)
    cache = torch.zeros((pages, page * 288), device='cuda', dtype=torch.uint8)
    _index_norm_rotate_quant_and_cache(data['key'], weights['key_norm'], latent, angles[ratio], index, cache,
                                       slots, 1e-20, page)
    result = {k: v[:live] for k, v in data.items()}
    packed = torch.cat((index[:, :page * 64].reshape(-1, 64), index[:, page * 64:].reshape(-1, 4)), 1)
    result.update(index=packed[:count], cache=cache.view(-1, 288)[:count])
    assert all(t.isfinite().all() for t in result.values())
    assert packed[count:].count_nonzero() == cache.view(-1, 288)[count:].count_nonzero() == 0
    assert result['index'].any(1).all() and result['cache'].any(1).all()
    return result


def difference(a, b):
    changed = a != b
    return [int(changed.sum()), int(changed.any(1).sum())]


def projections(layer, source, data, weights):
    # Hold even the input of the final key projection fixed. Its upstream latent may have changed.
    for role in ('gate', 'value', 'coeff', 'key'):
        if role not in data:
            continue
        x = data['latent' if role == 'key' else 'norm']
        w, dtype = weights[role], data[role].dtype
        valid = slice(1, LIVE, 2) if role == 'key' and layer != 20 else slice(LIVE)
        ref = x[valid].cpu().double() @ w.cpu().double().T
        if role == 'coeff':
            ref /= 64
        results = {}
        for method in ('stock', 'fixed'):
            out = [product(torch.nn.functional.pad(x, (0, 0, 0, m - LIVE)), w, dtype, method)[valid].cpu()
                   for m in WIDTHS]
            if method == 'stock':
                assert torch.equal(out[WIDTHS.index(source)], data[role][valid].cpu())
            else:
                assert torch.equal(*out)
            results[method] = dict(delta=difference(*out), mean_abs=[float((v - ref).abs().mean()) for v in out],
                                   rounded_misses=[int((v != ref.to(dtype)).sum()) for v in out])
        yield dict(test='product', layer=layer, source=source, role=role, elements=ref.numel(), **results)


def crossover(layer, source, control, weights, freq):
    x = control['norm']
    for method in ('stock', 'blocks', 'fixed'):
        small, large = [forward(x, weights, m, method, freq) for m in WIDTHS]
        delta = {k: difference(small[k], large[k]) for k in small}
        if method == 'stock':
            original = small if source == 512 else large
            assert all(torch.equal(original[k], control[k]) for k in original)
        else:
            assert not any(v[0] for v in delta.values()), (layer, source, method, delta)
        yield dict(test='cross', layer=layer, source=source, method=method, delta=delta,
                   slots=len(small['index']), index=digest(small['index']), cache=digest(small['cache']))

    # Shuffle the same rows rather than treating repeated rows as independent observations.
    seed = 6920 + layer + source
    x = x[torch.randperm(LIVE, generator=torch.Generator().manual_seed(seed))]
    a, b = [forward(x, weights, m, 'fixed', freq) for m in (2048, 3840)]
    assert all(torch.equal(a[k], b[k]) for k in a)
    yield dict(test='shuffle', layer=layer, source=source, seed=seed, widths=[2048, 3840],
               index=digest(a['index']), cache=digest(a['cache']))


def timing(layer, data, weights):
    for role in ('value', 'coeff', 'key'):
        if role not in data:
            continue
        x = data['latent' if role == 'key' else 'norm']
        for m in WIDTHS:
            padded = x[torch.arange(m, device='cuda') % LIVE]
            times = {method: [] for method in ('stock', 'blocks', 'fixed')}
            for method in [*times, *reversed(times)]:
                product(padded, weights[role], data[role].dtype, method, times=times[method])
            yield dict(test='timing', layer=layer, role=role, rows=m, us=times)


def main(snapshot, capture):
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    config = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=config), torch.device('cuda:0')).frequencies
    records = Path(__file__).with_name('kv-capture.jsonl').read_text().splitlines()
    hashes = {r['field']: r['hashes'] for r in map(json.loads, records) if 'field' in r}
    inputs = load_file(capture, device='cuda:0')
    assert config['kv_source_layer_ids'] == [2, 8, 14, 20]
    controls = {}
    for layer in config['kv_source_layer_ids']:
        weights = load(snapshot, layer)
        for i, size in enumerate(WIDTHS):
            x = inputs[f'{i}_{layer}_norm']
            assert x.shape == (LIVE, 5120)
            control = forward(x, weights, size, 'stock', freq)
            for key in control.keys() - {'index', 'cache'}:
                assert digest(control[key]) == hashes[f'{layer}_{key}'][i], (layer, size, key)
            controls[layer, size] = (control, weights)
    for (layer, size), (control, weights) in controls.items():
        for record in projections(layer, size, control, weights):
            print(json.dumps(record, separators=(',', ':')), flush=True)
        for record in crossover(layer, size, control, weights, freq):
            print(json.dumps(record, separators=(',', ':')), flush=True)
    for layer in (2, 20):
        for record in timing(layer, *controls[layer, 512]):
            print(json.dumps(record, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
