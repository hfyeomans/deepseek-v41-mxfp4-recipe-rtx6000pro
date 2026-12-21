"""CPU-only, read-only audit of a local Flash-1214 TP3 CSF export against its snapshot.

Usage: python3 weight_check.py [--predictor-only] SNAPSHOT INSPECT.json
Requires NumPy and a trusted, signature-verified inspect report. By default
check all three rank slices of the target and, for DSpark, the predictor.
--predictor-only skips the target, including its shared embedding and head.
Specific to the E71 target and E70 DSpark layouts, not a generic Flare decoder.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=16)
def mapped(path):
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(size))
    return header, np.memmap(path, mode='r', offset=size + 8)


def same(label, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f'{label}: {a.shape} {a.dtype} != {b.shape} {b.dtype}')
    if not np.array_equal(a, b):
        raise ValueError(f'{label}: values differ ({a.shape} {a.dtype})')


def unpack_words(tile):
    # Invert W4A8 QMMA lane placement without ever converting the FP4 nibbles.
    n, k = tile.shape[:2]
    words = tile.reshape(n, k, 4, 8, 8, 4, 4)
    return words.transpose(0, 3, 6, 4, 1, 2, 5).reshape(n * 256, k * 16)


def unpack_csf(data, count, rows, cols):
    # E71 has full 128 x 4 groups. Each row stores a base, each scale a
    # one-bit increment, and outliers a position and complete exponent byte.
    groups = rows * cols // 512
    pages = (groups + 31) // 32
    values = int.from_bytes(data[:8], 'little')
    codes = 1024 + count * rows
    origins = codes + count * rows * cols // 8
    offsets = origins + 4 * count * pages
    records = offsets + 2 * count * (groups + pages)
    bases = data[1024:codes].reshape(count, rows, 1)
    bits = np.unpackbits(data[codes:origins], bitorder='little').reshape(-1, 512)
    page = data[origins:offsets].view('<u4').reshape(count, pages)
    prefix = data[offsets:records].view('<u2').reshape(count, groups + pages)
    g = np.arange(groups)
    start = (page[:, g // 32] + prefix[:, g + g // 32]).ravel()
    stop = (page[:, g // 32] + prefix[:, g + g // 32 + 1]).ravel()
    n = (values - records) // 2
    assert start[0] == 0 and stop[-1] == n and np.all(start <= stop)
    assert np.array_equal(start[1:], stop[:-1])
    block = np.repeat(np.arange(len(start)), stop - start)
    pos = data[records:values].view('<u2')
    assert np.all(pos < 512)
    native = bits.reshape(count, rows // 128, cols // 4, 128, 4)
    native += bases.reshape(count, rows // 128, 1, 128, 1)
    bits[block, pos] = data[values:values + n]
    return native.swapaxes(2, 3).reshape(count, rows, cols), (values + n + 15) // 16 * 16


class Rank:
    def __init__(self, root, rank):
        self.root = root
        self.index = rank['rank']
        rebuild = rank['rebuild_weights']
        self.views = {v['name']: v for v in rebuild['views']}
        assert len(self.views) == len(rebuild['views']), f'duplicate view on rank {self.index}'
        self.draft_views = {name for name in self.views if name.startswith('weights.draft.')}
        self.draft_unavailable = {name for name in rebuild['unavailable'] if name.startswith('weights.draft.')}
        self.implicit_zeros = set()
        self.memory = rank['memory_map']
        assert not self.memory['strided_initializers']
        self.used = set()

    def span(self, view, offset):
        alloc = self.memory['allocations'][view['allocation']]['name']
        init, = [x for x in self.memory['initializers'] if x['allocation'] == alloc and
                 x['destination_offset'] <= offset < x['destination_offset'] + x['nbytes']]
        header, data = mapped(self.root / init['file'])
        assert header[init['tensor']]['data_offsets'] == [0, len(data)]
        start = init['source_offset']
        return data[start + offset - init['destination_offset']:start + init['nbytes']]

    def read(self, name, omitted=0):
        view = self.views[name]
        self.used.add(name)
        raw = self.span(view, view['offset'])[:view['nbytes']]
        # Rank 2 can omit trailing zero padding. Never invent bytes for real rows.
        assert len(raw) == view['nbytes'] - omitted, (name, len(raw), view['nbytes'], omitted)
        dtype = {1: 'u1', 2: '<u2', 4: '<u4'}[view['element_bytes']]
        return np.asarray(raw).view(dtype)

    def experts(self, source, src, dst, count):
        prefix = dst + 'experts.experts._impl.'
        if src.startswith('mtp.'):
            for name, order in (('w1_fp4', (3, 1)), ('w2_fp4', (2,))):
                refs = self.views[prefix + name]['sources']
                expected = [src + f'ffn.experts.{i}.w{p}.weight' for i in range(count) for p in order]
                assert [s['tensor'] for s in refs] == expected, prefix + name
        for key in ('a1_gscale', 'a2_gscale', 'w1_alphas', 'w2_alphas'):
            same(prefix + key, self.read(prefix + key).view('<f4'), np.ones(count, dtype='<f4'))
        # These scales live in initial-state, after the global factors. The
        # runtime scratch views themselves aren't serialized in rebuild_weights.
        v = self.views[prefix + 'a1_gscale']
        offset = v['offset'] + v['nbytes']
        up, size = unpack_csf(self.span(v, offset), 2*count, 768, 160)
        down, _ = unpack_csf(self.span(v, offset + (size + 255) // 256 * 256), count, 5120, 24)
        w31 = self.read(prefix + 'w1_fp4').reshape(count, 6, 40, 4, 8, 32, 4)
        w2 = self.read(prefix + 'w2_fp4').reshape(count, 20, 6, 4, 8, 32, 4)
        r = self.index
        for i in range(count):
            for proj, words, scales in ((3, w31[i, :3], up[2*i]), (1, w31[i, 3:], up[2*i+1]),
                                        (2, w2[i], down[i])):
                key = src + f'ffn.experts.{i}.w{proj}'
                weight = source(key + '.weight').view('<u4')
                scale = source(key + '.scale')
                axis = int(proj == 2)
                same(key + '.scale', scales, np.split(scale, 3, axis)[r])
                same(key + '.weight', unpack_words(words), np.split(weight, 3, axis)[r])
        return max(int(up.max()), int(down.max()))

    def part(self, a, width, axis, fill=0):
        rank = self.index
        x = a.swapaxes(0, axis)[rank*width:(rank+1)*width]
        pad = [(0, width-len(x))] + [(0, 0)] * (x.ndim - 1)
        return np.pad(x, pad, constant_values=fill).swapaxes(0, axis)

    def linear(self, source, name, names, rows=None, cols=None, heads=False):
        rank = self.index
        for suffix, unit in (('.weight', 1), ('.scale', 32)):
            chunks = []
            for key in names:
                a = source(key + suffix)
                if rows or cols:
                    a = self.part(a, (rows or cols) // unit, int(bool(cols)), 0 if unit == 1 else 127)
                if heads:
                    a = np.concatenate(np.split(a, 24, axis=1)[rank::3], axis=1)
                chunks.append(a)
            expected = np.concatenate(chunks, axis=0)
            if unit == 1:
                key = name + '.values'
                skip = expected.size // 3 if rows and rank == 2 and rows > 768 else 0
                same(key, self.read(key, skip), expected.ravel()[:expected.size-skip])
            else:
                key = name + '.scale_mma'
                packed = self.read(key).reshape(-1, expected.shape[1]//4, 32, 4, 4)
                actual = packed.transpose(0, 3, 2, 1, 4).reshape(-1, expected.shape[1])
                same(key, actual, expected.repeat(32, axis=0))

    def layer(self, source, layer, *, draft=False):
        src = f'mtp.{layer}.' if draft else f'layers.{layer}.'
        dst = f'weights.draft.layers[{layer}].' if draft else f'weights.layers[{layer}].'
        attn = src + 'attn.'
        shared = src + 'ffn.shared_experts.'
        self.linear(source, dst+"attention['qkv_a'].weight", [attn+'wq_a', attn+'wkv'])
        self.linear(source, dst+"attention['q_b'].weight", [attn+'wq_b'], rows=12288)
        self.linear(source, dst+"attention['output'].wo_a", [attn+'wo_a'], rows=3072)
        self.linear(source, dst+"attention['output'].wo_b", [attn+'wo_b'], cols=3072)
        self.linear(source, dst+'experts.shared.gate_up.weight', [shared+'w1', shared+'w3'], rows=768)
        self.linear(source, dst+'experts.shared.down.weight', [shared+'w2'], cols=768)
        if not draft and dst + "attention['index_q'].weight.values" in self.views:
            self.linear(source, dst+"attention['index_q'].weight", [attn+'indexer.wq_b'])
        same(attn + 'sink', self.read(dst + "attention['sink']"), self.part(source(attn+'attn_sink'), 24, 0))
        if not draft and layer in (1, 14):
            name = src + 'engram.'
            self.linear(source, dst+"engram['projection'].weight", [name+'wkv'], heads=True)
            prod = widen(source(name+'q_weight')) * widen(source(name+'k_weight'))
            same(name, self.read(dst + "engram['weight']"), prod.view('<u4').ravel())
        if draft:
            for norm in ('q_norm', 'kv_norm'):
                self.replica(source, dst+f"attention['{norm}']", attn+norm+'.weight')
            for view, key in (('router', 'weight'), ('correction', 'bias'), ('vision_correction', 'bias_vl')):
                self.replica(source, dst+'experts.'+view, src+'ffn.gate.'+key)
            for key in ('hc_attn_fn', 'hc_attn_base', 'hc_attn_scale', 'hc_ffn_fn', 'hc_ffn_base',
                        'hc_ffn_scale', 'attn_norm.weight', 'ffn_norm.weight'):
                self.replica(source, dst+f"residual['{key}']", src+key)
        return self.experts(source, src, dst, 128 if draft else 384)

    def replica(self, source, name, tensor):
        v = self.views[name]
        x = source(tensor)
        assert list(x.shape) == v['shape'], name
        # The host-parked Markov embedding has no source annotation.
        expected = [] if name == 'weights.draft.markov_embedding' else [tensor]
        assert [s['tensor'] for s in v['sources']] == expected, name
        if tensor.endswith(('.ffn.gate.bias', '.ffn.gate.bias_vl')):
            # Helios allocate_device zeroes partially stored device allocations
            # before applying initializers. Only these six FP32 vectors can be
            # implicit; prove the whole in-bounds view is a hole, not a short read.
            alloc = self.memory['allocations'][v['allocation']]
            start, end = v['offset'], v['offset'] + v['nbytes']
            inits = [i for i in self.memory['initializers'] if i['allocation'] == alloc['name']]
            if not any(i['destination_offset'] < end and start < i['destination_offset'] + i['nbytes']
                       for i in inits):
                assert alloc['memory'] == 'DEVICE' and alloc['sizing'] is None and 0 <= start < end <= alloc['nbytes']
                assert sum(i['nbytes'] for i in inits) == alloc['stored_bytes'] < alloc['nbytes']
                assert v['dtype'] == 'float32' and v['stride'] == [1] and v['element_bytes'] == 4
                assert v['nbytes'] == x.nbytes == 512
                same(name, np.zeros(128, dtype='<u4'), x)
                self.implicit_zeros.add(tensor)
                self.used.add(name)
                return
        same(name, self.read(name), x.ravel())

    def predictor(self, source):
        # DSparkWeights.load replicates main_proj at TP3 and packs a second
        # copy of each layer's WKV projection in context_kv, in layer order.
        dst = 'weights.draft.'
        scratch = {dst + f'layers[{i}].experts.experts._impl.w{p}_blockscale'
                   for i in range(3) for p in (1, 2)}
        assert self.draft_unavailable == scratch, sorted(self.draft_unavailable ^ scratch)
        self.linear(source, dst+'main_projection.weight', ['mtp.0.main_proj'])
        self.linear(source, dst+'context_kv.weight', [f'mtp.{i}.attn.wkv' for i in range(3)])
        for name, tensor in (('main_norm', 'mtp.0.main_norm.weight'), ('norm', 'mtp.2.norm.weight'),
                             ('markov_embedding', 'mtp.2.markov_head.embed.weight'),
                             ('markov_head', 'mtp.2.markov_head.head.weight'),
                             ('confidence_head', 'mtp.2.confidence_head.proj.weight')):
            self.replica(source, dst+name, tensor)
        maxima = [self.layer(source, i, draft=True) for i in range(3)]
        assert self.draft_views == self.used, sorted(self.draft_views ^ self.used)
        return maxima

    def remaining(self, source):
        for name in self.views.keys() - self.used:
            v = self.views[name]
            omitted = 0
            if name.startswith("weights.vision['"):
                x = source(name.split("'")[1])
            elif name == 'weights.embedding':
                x = source('embed.weight')
            elif name == 'weights.head':
                x = source('head.weight')[43136*self.index:43136*(self.index+1)]
                omitted = (43136-len(x))*5120*2
            else:
                src, = v['sources']
                x = source(src['tensor'])
                if src['tensor'].endswith('.compressor.norm.weight'):
                    x = widen(x).view('<u4')
            same(name, self.read(name, omitted), x.ravel())


def widen(x):
    assert x.dtype == '<u2'
    return (x.astype('<u4') << 16).view('<f4')


def engrams(root, source, config):
    # DeepSeek's 24 buckets per layer get successive, globally distinct sizes.
    # Shard r contains heads r, r+3, ..., in that order, including all scales.
    size = config['engram_vocab_size'] - 1
    for idx, layer in enumerate(config['engram_layer_ids']):
        edges = [0]
        for _ in range(24):
            size += 1
            while any(size % d == 0 for d in range(2, math.isqrt(size)+1)):
                size += 1
            edges.append(edges[-1] + size)
        assert edges[-1] == config['engram_num_embeddings'][idx]
        for key in ('weight', 'scale'):
            x = source(f'layers.{layer}.engram.embed.{key}')
            assert len(x) == edges[-1]
            for r in range(3):
                path = root / f'deployments/gb202-tp3/engram-{idx}-shard-{r}-{key}s.safetensors'
                _, data = mapped(path)
                offset = 0
                for head in range(r, 24, 3):
                    block = x[edges[head]:edges[head+1]].ravel()
                    for start in range(0, len(block), 32 << 20):
                        part = block[start:start+(32 << 20)]
                        same(path.name, data[offset:offset+len(part)], part)
                        offset += len(part)
                assert offset == len(data)
        print(json.dumps(dict(engram_layer=layer, rows=edges[-1], shards=3)), flush=True)


def routed_stats(checked, maxima):
    assert max(maxima) <= 247
    routed = {name: n for name, n in checked.items() if '.ffn.experts.' in name}
    return dict(fp4_bytes=sum(n for k, n in routed.items() if k.endswith('.weight')),
                scale_bytes=sum(n for k, n in routed.items() if k.endswith('.scale')),
                scale_max=max(maxima), scale_cap=247)


def main(snapshot, inspect, predictor_only=False):
    data = json.loads(inspect.read_bytes())
    info = data['core']
    assert info['signatures_verified'] is True and info['tensor_parallel'] == 3
    prep = data['preparation']
    assert prep['checkpoint_revision'] == snapshot.name
    params = {p['key']: p['value'] for p in prep.get('parameters', [])}
    dspark = params.get('speculation.has_draft') is True
    if dspark:
        assert params['speculation.method'] == 'dspark' and '--no-mtp' not in prep['reproduction_args']
    else:
        assert not predictor_only, '--predictor-only requires a DSpark export'
        assert '--no-mtp' in prep['reproduction_args']
    root = Path(info['path']).parent
    ranks = [Rank(root, r) for r in data['ranks']]
    assert [r.index for r in ranks] == [0, 1, 2]
    index = json.loads((snapshot / 'model.safetensors.index.json').read_bytes())['weight_map']
    mtp = {key for key in index if key.startswith('mtp.')}
    checked = {}

    def source(name):
        header, buf = mapped(snapshot / index[name])
        meta = header[name]
        a, b = meta['data_offsets']
        checked[name] = b - a
        dtype = {'BF16': '<u2', 'F32': '<u4', 'F8_E4M3': 'u1', 'F8_E8M0': 'u1', 'I8': 'u1'}[meta['dtype']]
        return np.asarray(buf[a:b]).view(dtype).reshape(meta['shape'])

    report = dict(core=info['core_id'], revision=snapshot.name)
    if dspark:
        # Consume all draft views before the target's catch-all remaining().
        by_rank = [r.predictor(source) for r in ranks]
        assert mtp == checked.keys(), sorted(mtp ^ checked.keys())[:5]
        zeros = ranks[0].implicit_zeros
        assert all(r.implicit_zeros == zeros for r in ranks)
        for layer, scales in enumerate(zip(*by_rank)):
            print(json.dumps(dict(mtp_layer=layer, scale_max=scales)), flush=True)
        report.update(mtp_tensors=len(checked), mtp_bytes=sum(checked.values()),
                      mtp_views_per_rank=[len(r.draft_views) for r in ranks],
                      mtp_implicit_zero_tensors=len(zeros), mtp_implicit_zero_bytes=sum(checked[k] for k in zeros),
                      mtp_lossy_transforms=[], excluded_mtp_tensors=0)
        stats = routed_stats(checked, [max(row) for row in by_rank])
        report.update({'mtp_' + k: v for k, v in stats.items()})
        checked.clear()
    else:
        assert not any(r.draft_views or r.draft_unavailable for r in ranks)

    if predictor_only:
        report.update(excluded_target_tensors=len(index)-len(mtp))
    else:
        maxima = []
        for layer in range(40):
            for r in ranks:
                maxima.append(r.layer(source, layer))
            print(json.dumps(dict(layer=layer, scale_max=maxima[-3:])), flush=True)
        for r in ranks:
            r.remaining(source)
        engrams(root, source, json.loads((snapshot / 'config.json').read_bytes())['text_config'])
        target = index.keys() - mtp
        assert target == checked.keys(), sorted(target ^ checked.keys())[:5]
        report.update(target_tensors=len(checked), target_bytes=sum(checked.values()),
                      excluded_mtp_tensors=0 if dspark else len(mtp), **routed_stats(checked, maxima))
    print(json.dumps(report))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O: assertions check coverage and layout')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('inspect', type=Path)
    parser.add_argument('--predictor-only', action='store_true', help='check DSpark without reading target tensors')
    main(**vars(parser.parse_args()))
