"""Replay natural continuations varying the last graph or, with --split, the last two chunks."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from hyperflare_recipes.components.rotary import CompressedRotary, _angles
from safetensors import safe_open
from safetensors.torch import load_file

import carry_replay as carry
import expert_replay as expert
import kv_attention
import kv_replay as kv
import layer0_replay as base
import suffix_replay as suffix
import tail_replay as tail
from holdouts import END, prompts
from tp3_replay import collective

TAILS = ((1024,), (3072,), (3840,))
SPLITS = ((3840, 3072), (3072, 3072))


def controls(cases, captures, paths, start):
    rows = map(json.loads, Path(__file__).with_name('holdout-live.jsonl').read_text().splitlines())
    manifest = {(r['case'], r['live'], r['width']): r for r in rows if 'live' in r}
    observed = {}
    for name, case in cases.items():
        signatures = set()
        for path in paths:
            *parents, width = path
            live = END - start - sum(parents)
            r = manifest[name, live, width]
            signatures.add(r['parent' if parents else 'prefix'])
            assert r['input'] == base.digest(case['ids']) and r['target'] == case['target']
            refs = [load_file(captures / f'{name}-parent-{w}.safetensors') for w in parents]
            ref = load_file(captures / f'{name}-{live}-{width}.safetensors')
            assert kv.digest(ref['vocab']) == r['vocab'] and int(ref['vocab'].argmax()) == r['winner']
            refs.append(ref)
            if path != paths[0]:
                for k, t in refs[0].items():
                    if k == 'windows' or k.endswith(('_precache', '_preindex')):
                        assert torch.equal(t, observed[name, paths[0]][0][k])
            observed[name, path] = refs
        assert len(signatures) == 1
    return observed


def prefill(i, params, states, path, fixed, ops, lookup, incoming, refs, freq, start):
    prefix = {k: incoming[f'{i}_{k}'].cuda() for k in ('preindex', 'precache')} if params[-1] else {}
    window = incoming['windows'][i].cuda()
    chunks = []
    offset = 0
    for j, (w, ref) in enumerate(zip(path, refs, strict=True)):
        count = len(states[j]['residual'])
        engram = None
        if lookup is not None:
            x, shards, weights = lookup
            variant = 'streamk' if w == 1024 and not fixed else 'dp'
            engram = carry.engram(x[offset:offset + count], shards, w, variant)['proj'], weights
        states[j], marks = tail.step(i, params, states[j], w, fixed, ops[w, fixed and w != 1024],
                                     engram, window, freq, prefix, start=start + offset)
        chunks.append(marks)
        if not fixed and prefix:
            for k in ('index', 'cache'):
                suffix.verify(ref, f'{i}_{k}', marks[k])
        offset += count
        if j + 1 == len(path):
            break
        # The next chunk reads only computed pages and the preceding 128 rows, never the capture.
        assert count == w and count % 128 == 0
        window = states[j].get('window')  # Layer 20 emits global keys only.
        if prefix:
            cache = prefix['precache']
            prefix = dict(preindex=kv_attention.index_pool(prefix['preindex'], marks['index']),
                          precache=torch.cat((cache, marks['cache'].view(-1, cache.size(1)))))
        if not fixed:
            if window is not None:
                suffix.verify(refs[j + 1]['windows'], i, window)
            for k, t in prefix.items():
                suffix.verify(refs[j + 1], f'{i}_{k}', t)
    assert start + offset == END
    # Align on logical token or emitted KV row, not the graph's physical boundary.
    joint = marks if len(chunks) == 1 else {k: torch.cat([chunk[k] for chunk in chunks]) for k in marks}
    return marks, tail.check(joint), prefix


def worker(rank, url, snapshot, captures, split):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3)
    device = torch.device('cuda', rank)
    cases = dict(prompts(snapshot))
    paths, start = (SPLITS, 7680) if split else (TAILS, kv.START)
    observed = controls(cases, captures, paths, start)
    cfg = json.loads((snapshot / 'config.json').read_text())['text_config']
    freq = CompressedRotary(SimpleNamespace(text=cfg), device).frequencies
    angles = torch.empty((suffix.ROWS, 64), device='cuda')
    _angles[(suffix.ROWS,)](torch.arange(END - suffix.ROWS, END, device='cuda'), freq[True], angles, True)
    ops = {} if split else {(1024, False): collective(device, 'oneshot', 1024)}
    for w in (3072, 3840):
        for fixed in (False, True):
            ops[w, fixed] = collective(device, 'direct' if fixed else 'ring', w // 2)
    channels, reductions = zip(suffix.collective(device, False), suffix.collective(device, True))
    norm, weight = suffix.head_weights(snapshot, rank)
    with safe_open(snapshot / 'model-00002-of-00048.safetensors', framework='pt') as f:
        table = f.get_tensor('embed.weight')
        emb = {name: table[case['ids'][start:]].cuda() for name, case in cases.items()}

    # Finish all unmodified paths and check their full vocabulary before testing the replacement.
    for fixed in (False, True):
        states = {}
        for name, path in observed:
            parts = (emb[name],) if not split else emb[name].split([path[0], END - start - path[0]])
            states[name, path] = [dict(residual=x[:, None].expand(-1, 4, -1).contiguous()) for x in parts]
        hashes = {key: [] for key in observed}
        for i in range(40):
            layer, qkv = base.load_layer(snapshot, i)
            params = layer, qkv, base.rank_weights(layer, rank), expert.load(snapshot, rank, i)
            writer = kv.load(snapshot, i) if i in cfg['kv_source_layer_ids'] else None
            lookups = {}
            if i in cfg['engram_layer_ids']:
                lookup, shards, weights = carry.load(snapshot, i)
                lookups = {name: (lookup(case['ids'], END - start), shards, weights) for name, case in cases.items()}
            for name in cases:
                incoming = observed[name, paths[0]][0]
                for path in paths:
                    key = name, path
                    ref = observed[key][-1]
                    if i <= 20:
                        marks, signature, prefix = prefill(i, (*params, writer), states[key], path, fixed, ops,
                                                           lookups.get(name), incoming, observed[key], freq, start)
                        hashes[key].append(signature)
                        if i == 20:
                            index, cache = suffix.pools((prefix['preindex'], prefix['precache']), marks)
                            states[key] = dict(norm=marks['norm'][-128:], residual=marks['residual'][-128:].clone(),
                                               controls=tuple(marks[k][-128:] for k in ('pre', 'post', 'comb')),
                                               index=index, cache=cache)
                    if i >= 20:
                        marks, _ = suffix.step(i, params, states[key], angles, reductions, END)
                        hashes[key].append(tail.check(marks))
                    if not fixed:
                        fields = ['logits', 'ids', 'weights']
                        if i < 3:
                            fields.append('ffn')
                        if i == 20:
                            fields.append('norm')
                        if i >= 20 and i % 4 == 0:
                            fields.extend(('selected', 'scores'))
                        for k in fields:
                            suffix.verify(ref, f'{i}_{k}', marks[k])
                    elif path != paths[0]:
                        assert hashes[key] == hashes[name, paths[0]], (name, path, i)
            if rank == 0:
                print('fixed' if fixed else 'control', i, file=sys.stderr, flush=True)
        for name, case in cases.items():
            outputs = []
            target = case['target']
            for path in paths:
                key = name, path
                hidden, shard, full = suffix.head(states[key], norm, weight, cfg['rms_norm_eps'])
                vocab = full[:, :cfg['vocab_size']]
                assert not full[:, cfg['vocab_size']:].count_nonzero()
                tail.check(dict(hidden=hidden, vocab=vocab))
                if not fixed:
                    ref = observed[key][-1]
                    suffix.verify(ref, 'hidden', hidden)
                    suffix.verify(ref, f'head_{rank}', shard)
                    suffix.verify(ref, 'vocab', vocab)
                outputs.append(vocab)
                if rank == 0:
                    logp = vocab[0].double().log_softmax(0)
                    vals, ids = logp.topk(2)
                    geometry = dict(parent=path[0], live=END - start - path[0]) if split else dict(width=path[0])
                    delta = 'changed_vs_768' if split else 'changed_vs_1024'
                    print(json.dumps(dict(case=name, **geometry, fixed=fixed, handoff=hashes[key][20],
                                          layer39=hashes[key][-1], vocab=kv.digest(vocab), winner=int(ids[0]),
                                          gap=float(vals[0] - vals[1]), target=target, logp=float(logp[target]),
                                          rank=1 + int((logp > logp[target]).sum()),
                                          **{delta: int((vocab != outputs[0]).sum())}),
                                     separators=(',', ':'), allow_nan=False), flush=True)
            if fixed:
                assert all(torch.equal(outputs[0], t) for t in outputs[1:])
    dist.barrier()
    for channel, *_ in ops.values():
        channel.close()
    for channel in channels:
        channel.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('captures', type=Path)
    parser.add_argument('--split', action='store_true')
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        args = ((Path(directory) / 'group').as_uri(), options.snapshot, options.captures, options.split)
        torch.multiprocessing.spawn(worker, args, nprocs=3)
