"""Screen KV projection arithmetic at the ten signed prefill capacities, outside the server."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from hyperflare_recipes.components.rotary import CompressedRotary
from safetensors.torch import load_file

from kv_replay import LIVE, WIDTHS, digest, forward, load, product

CAPACITIES = (128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 3840)


@contextmanager
def policy(method):
    if method != 'nosplit':
        yield method
        return
    mm = torch.backends.cuda.matmul
    saved = mm.allow_bf16_reduced_precision_reduction, mm.allow_bf16_reduced_precision_reduction_split_k
    backend = torch.backends.cuda.preferred_blas_library()
    try:
        torch.backends.cuda.preferred_blas_library('cublaslt')
        mm.allow_bf16_reduced_precision_reduction = (False, False)
        assert not mm.allow_bf16_reduced_precision_reduction and not mm.allow_bf16_reduced_precision_reduction_split_k
        yield 'stock'
    finally:
        mm.allow_bf16_reduced_precision_reduction = saved
        torch.backends.cuda.preferred_blas_library(backend)


def screen(x, w, dtype, seed):
    # Compare the same 128 inputs at different row offsets, not only the first tile.
    gen = torch.Generator().manual_seed(seed)
    subset = x[torch.randperm(len(x), generator=gen)[:128]]
    ref = subset.cpu().double() @ w.cpu().double().T
    if len(w) == 32:
        ref /= 64
    inputs = []
    for rows in CAPACITIES:
        sample = x[torch.randint(len(x), (rows,), generator=gen)]
        positions = torch.randperm(rows, generator=gen)[:128].cuda()
        sample[positions] = subset
        inputs.append((sample, positions))
    for method in ('stock', 'nosplit', 'fixed'):
        with policy(method) as mode:
            out = [product(a, w, dtype, mode)[idx].cpu() for a, idx in inputs]
        assert all(z.isfinite().all() for z in out)
        yield method, dict(changed=[int((z != out[0]).sum()) for z in out],
                           max_mean_abs=max(float((z - ref).abs().mean()) for z in out),
                           max_misses=max(int((z != ref.to(dtype)).sum()) for z in out))


def main(snapshot, capture):
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    config = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=config), torch.device('cuda:0')).frequencies
    inputs = load_file(capture, device='cuda:0')
    records = Path(__file__).with_name('kv-capture.jsonl').read_text().splitlines()
    hashes = {r['field']: r['hashes'] for r in map(json.loads, records) if 'field' in r}
    print(json.dumps(dict(capacities=CAPACITIES, rows=128, torch=torch.__version__)))
    for layer in (2, 8, 14, 20):
        w = load(snapshot, layer)
        for i, size in enumerate(WIDTHS):
            norm = inputs[f'{i}_{layer}_norm']
            d = forward(norm, w, size, 'stock', freq)
            for key in d.keys() - {'index', 'cache'}:
                assert digest(d[key]) == hashes[f'{layer}_{key}'][i]
            for role in ('value', 'gate', 'coeff', 'key'):
                if role not in d:
                    continue
                x = d['latent'] if role == 'key' else norm
                if role == 'key' and layer != 20:
                    x = x[1::2]
                seed = 69210 + 2 * layer + i
                results = dict(screen(x, w[role], d[role].dtype, seed))
                print(json.dumps(dict(layer=layer, source=size, role=role, seed=seed, **results),
                                 separators=(',', ':')), flush=True)
    for rows in WIDTHS:
        x = inputs['0_2_norm'][torch.arange(rows, device='cuda') % LIVE]
        weight = load(snapshot, 2)['value']
        times = {k: [] for k in ('stock', 'nosplit', 'fixed', 'blocks')}
        for method in [*times, *reversed(times)]:
            with policy(method) as mode:
                product(x, weight, torch.float32, mode, times=times[method])
        print(json.dumps(dict(rows=rows, layer=2, role='value', us=times)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
