"""TK.3b: isolate activation precision on E59's GPU-resident expert routes."""
import json
from pathlib import Path
import runpy
import sys

from flashinfer import mxfp4_quantize, mxfp8_quantize
from flashinfer.tllm_enums import SfLayout
import torch

from handoffs import samples

reference = runpy.run_path('scripts/test-kt-one-layer.py')
dequant = reference['dequant_mxfp4']


def roundtrip(x, bits):
    if bits == 16:
        return x.float()
    if bits == 4:
        q, scales = mxfp4_quantize(x, sfLayout=SfLayout.layout_linear)
        return dequant(q, scales.reshape(len(x), -1), x.device)
    assert bits == 8
    q, scales = mxfp8_quantize(x, is_sf_swizzled_layout=False)
    scale = scales.view(torch.float8_e8m0fnu).float().reshape(len(x), -1)
    return q.float() * scale.repeat_interleave(32, dim=1)


def expert(x, gate, up, down, bits):
    a = roundtrip(x, bits)
    g = (a @ gate.T).clamp(max=10)
    u = (a @ up.T).clamp(-10, 10)
    hidden = (torch.nn.functional.silu(g) * u).bfloat16()
    return roundtrip(hidden, bits) @ down.T


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    routes = Path('/routes')
    manifest = json.loads((routes/'manifest.json').read_text())
    snapshot = manifest['config']['SNAPSHOT']
    assert snapshot == '8108c1f477ea07125394e8be834696f6f9b13cfe'
    root = Path('/model/snapshots')/snapshot
    assert json.loads((root/'config.json').read_text())['text_config']['swiglu_limit'] == 10
    snap = reference['Snapshot'](root)
    mapping = json.loads(Path('config/expert-map-el8-mix-219.json').read_text())['gpu']
    captures = {w: [layers for _, layers in samples(routes, w)] for w in (1, 4)}
    assert all(len(steps) == 56 for steps in captures.values())
    for layer in range(40):
        hot = sorted(mapping[str(layer)])
        assert len(set(hot)) == len(hot) == 219
        batch = [step[layer] for steps in captures.values() for step in steps]
        x, ids, weights = [torch.cat([t[key] for t in batch])
                           for key in ('hidden_states', 'topk_ids', 'topk_weights')]
        assert x.shape == (280, 5120) and x.dtype == torch.bfloat16
        assert ids.shape == weights.shape == (280, 6) and ((ids >= 0) & (ids < 384)).all()
        x, weights = x.cuda(), weights.cuda()
        # Sum GPU contributions in the same physical slot order in each arm.
        sums = {bits: torch.zeros_like(x, dtype=torch.float32) for bits in (16, 8, 4)}
        for slot in ids[ids < 219].unique().tolist():
            rows, cols = torch.where(ids == slot)
            assert rows.unique().numel() == rows.numel()
            rows, cols = rows.cuda(), cols.cuda()
            prefix = f'layers.{layer}.ffn.experts.{hot[slot]}'
            matrices = [dequant(snap.get(f'{prefix}.w{i}.weight'), snap.get(f'{prefix}.w{i}.scale'), 'cuda')
                        for i in (1, 3, 2)]
            for bits, out in sums.items():
                out[rows] += weights[rows, cols, None] * expert(x[rows], *matrices, bits)
        for width, part in ((1, slice(0, 56)), (4, slice(56, None))):
            ref = sums[16][part]
            row = dict(manifest=manifest['content_hash'], layer=layer, width=width,
                       rows=len(ref), routes=int((ids[part] < 219).sum()), ref_sq=float(ref.square().sum()))
            assert row['ref_sq'] > 0
            for bits in (8, 4):
                diff = sums[bits][part] - ref
                row[f'a{bits}_error_sq'] = float(diff.square().sum())
            print(json.dumps(row, allow_nan=False), flush=True)
        print(f'layer {layer} complete', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
