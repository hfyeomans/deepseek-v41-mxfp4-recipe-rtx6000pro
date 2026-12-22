"""Check Hyperflare Recipes #511's rank reconstruction on one GPU, without an export."""
import argparse
import json
from pathlib import Path

import torch
from b12x.gemm import blockscaled, wo_projection
from hyperflare_recipes.components.weight_gather import reconstruct_ds41_attention_scratch_views
from hyperflare_recipes.recipes.deepseek41.tp3_policy import rotated_attention_group_range
from safetensors import safe_open


def shard(weights, first, last):
    def part(name, unit, axis=0):
        t = weights[name].narrow(axis, first * unit, (last - first) * unit)
        return t.contiguous().cuda()

    q = blockscaled.pack_weight(
        part('wq_b.weight', 4096), part('wq_b.scale', 128).view(torch.uint8).repeat_interleave(32, 0),
        recipe='mxfp8', retain_scale_rows=False,
    )
    out = wo_projection.pack_weights(
        part('wo_a.weight', 1024), part('wo_a.scale', 32),
        part('wo_b.weight', 1024, 1), part('wo_b.scale', 32, 1),
        groups=last - first, group_width=4096, rank=1024, hidden=5120,
        block_size=(32, 32), include_tiled=False,
    )
    return {'q_b': q, 'output': out, 'sink': part('attn_sink', 8)}


def check(layer, weights, text, swap):
    spans = [rotated_attention_group_range(8, r, 3, layer) for r in range(3)]
    groups = tuple(b - a for a, b in spans)
    expected = ((3, 3, 2), (3, 2, 3), (2, 3, 3))[layer % 3]
    if groups != expected or [i for a, b in spans for i in range(a, b)] != list(range(8)):
        raise ValueError(f'layer {layer}: incorrect group ownership {spans}')
    ranks = [shard(weights, a, b) for a, b in spans]
    if swap:
        ranks[0], ranks[1] = ranks[1], ranks[0]
    full = reconstruct_ds41_attention_scratch_views(ranks, text, rank_groups=groups)

    def match(name, actual, expected):
        if not torch.equal(actual.view(torch.uint8).cpu(), expected.view(torch.uint8)):
            raise ValueError(f'layer {layer}: {name} differs from checkpoint')

    for key, packed in [('wq_b', full.q_b.weight), ('wo_a', full.output.wo_a), ('wo_b', full.output.wo_b)]:
        w, s = weights[key + '.weight'], weights[key + '.scale']
        data = packed.values.permute(2, 0, 1) if key == 'wo_a' else packed.values
        match(key, data.reshape_as(w), w)
        scales = packed.scale_mma.permute(5, 2, 1, 0, 4, 3).reshape(w.size(0), -1)
        match(key + '.scale', scales, s.view(torch.uint8).repeat_interleave(32, 0))
    match('attn_sink', torch.cat([r['sink'] for r in ranks]), weights['attn_sink'])
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('snapshot', type=Path)
    cli.add_argument('--swap', action='store_true', help='negative control: swap two equal-width ranks on layer 0')
    args = cli.parse_args()
    text = json.loads((args.snapshot / 'config.json').read_text())['text_config']
    index = json.loads((args.snapshot / 'model.safetensors.index.json').read_text())['weight_map']
    for layer in range(43):
        prefix = (f'layers.{layer}' if layer < 40 else f'mtp.{layer - 40}') + '.attn.'
        names = ['attn_sink'] + [f'{k}.{s}' for k in ('wq_b', 'wo_a', 'wo_b') for s in ('weight', 'scale')]
        file, = {index[prefix + name] for name in names}
        with safe_open(args.snapshot / file, framework='pt') as src:
            weights = {n: src.get_tensor(prefix + n) for n in names}
            groups = check(layer, weights, text, args.swap)
        if args.swap:
            raise RuntimeError('swapped ranks went undetected')
        print(json.dumps(dict(layer=layer, groups=groups, exact=len(names),
                              source_bytes=sum(t.nbytes for t in weights.values()))))


if __name__ == '__main__':
    main()
