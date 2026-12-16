"""Offline E56 route replay in the CPU-only recipe image. One trace per request."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

L, E, G = 40, 384, 219


def recover(ring, prompt, completion, perm):
    # Reset zeros the buffer but does not rewind the cursor. The only
    # multi-token pass is the prefill, which produces the first output token.
    totals = ring.sum(axis=2)
    start, = np.flatnonzero(totals[:, 0] > 12)
    order = (start + np.arange(len(ring))) % len(ring)
    assert 2 < completion < len(ring)
    assert (totals[start] == prompt * 12).all()
    # SGLang overlap schedules one more forward before processing the final
    # result. Validate that pass, but only score steps that produced output.
    assert (totals[order[1:completion+1]] == 12).all()
    assert not ring[order[completion+1:]].any()
    assert (ring[start] >= 0).all() and not (ring[start] % 2).any()
    pre = np.take_along_axis(ring[start] // 2, perm.argsort(axis=1), axis=1)
    decode = ring[order[1:completion+1]]
    assert ((decode == 0) | (decode == 2)).all()
    _, layers, slots = np.nonzero(decode)
    ids = perm[layers, slots].reshape(len(decode), len(perm), 6)
    return pre, ids[:-1]


def metric(ids, mask):
    missed = ~mask[np.arange(len(mask))[:, None], ids]
    return dict(steps=len(ids), cpu_routes=int(missed.sum()), cpu_layers=int(missed.any(axis=2).sum()))


def normalize(counts):
    return counts / counts.sum(axis=1, keepdims=True)


def select(score, prior, limit):
    order = np.lexsort((-prior, -score), axis=1)
    return order.argsort(axis=1) < limit


def fit(families, prior, limit):
    equal = np.mean([normalize(counts) for counts in families], axis=0)
    return {'balanced': select(equal, prior, limit), 'blend': select(equal + prior, prior, limit)}


def calibration():
    prior = np.zeros((L, E))
    for key, weight in [('D', .3), ('E', .3), ('A', .2), ('B', .2)]:
        counts = json.loads(Path(f'evidence/t38/el8-counts/counts-{key}.json').read_text())['layers']
        prior += weight * normalize(np.array([counts[str(i)] for i in range(L)]))
    gpu = json.loads(Path('config/expert-map-el8-mix-219.json').read_text())['gpu']
    perm = []
    for i in range(L):
        hot = sorted(gpu[str(i)])
        assert len(hot) == len(set(hot)) == G and 0 <= min(hot) <= max(hot) < E
        perm.append(hot + sorted(set(range(E)) - set(hot)))
    perm = np.array(perm)
    served = perm.argsort(axis=1) < G
    assert np.array_equal(select(prior, prior, G), served)
    return prior, perm, served


def trace(root, row, perm, served):
    import torch
    copies = []
    for j, expected in enumerate(row['dump_sha256']):
        path = root / f"{row['key']}-{j}.pt"
        with path.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected
        dump = torch.load(path, weights_only=True, map_location='cpu')
        copies.append(dump['logical_count'].numpy())
    ring = copies[0]
    assert ring.shape == (528, L, E) and ring.dtype == np.int32
    assert all(np.array_equal(ring, other) for other in copies[1:])
    pre, ids = recover(ring, row['prompt_tokens'], row['completion_tokens'], perm)
    physical = ring[:, :, G:].sum(axis=2) // 2
    start = ring[:, 0].sum(axis=1).argmax()
    assert pre[~served].sum() == physical[start].sum()
    physical[[start, (start + row['completion_tokens']) % len(ring)]] = 0
    check = metric(ids, served)
    assert check['cpu_routes'] == physical.sum() and check['cpu_layers'] == np.count_nonzero(physical)
    return pre, ids


def main(root):
    from record import TRAIN, UNSEEN, digest
    traffic = json.loads((root / 'traffic.json').read_text())
    assert traffic['client_sha256'] == digest(Path(__file__).with_name('record.py').read_text())
    assert [r['key'] for r in traffic['runs']] == [f'{f}-{i}' for f in TRAIN+UNSEEN for i in range(8)]
    assert len({r['prompt_sha256'] for r in traffic['runs']}) == 56
    prior, perm, served = calibration()
    counts = {f: np.zeros((L, E), dtype=np.int64) for f in TRAIN}
    held = {}
    for row in traffic['runs'][:8*len(TRAIN)]:
        pre, ids = trace(root, row, perm, served)
        key = row['key']
        split = len(ids)//2
        np.add.at(counts[key.split('-')[0]], (np.arange(L)[:, None], ids[:split]), 1)
        held[key] = pre, ids[split:]
    maps = fit(counts.values(), prior, G)
    for name, mask in maps.items():
        gpu = {str(i): np.flatnonzero(layer).tolist() for i, layer in enumerate(mask)}
        doc = dict(num_experts=E, num_gpu_experts=G, source=f'E56 1214 {name} early decode', gpu=gpu)
        (root / f'{name}.json').write_text(json.dumps(doc, separators=(',', ':'))+'\n')
        print(name, int((mask & ~served).sum()), 'changed slots', flush=True)

    maps = {'el8': served, **maps}
    scores = {}
    for row in traffic['runs']:
        key = row['key']
        pre, ids = held[key] if key in held else trace(root, row, perm, served)
        scores[key] = {name: dict(**metric(ids, mask), prefill_cpu=int(pre[~mask].sum()),
                                  prefill_tokens=row['prompt_tokens']) for name, mask in maps.items()}
    (root / 'scores.json').write_text(json.dumps(scores, indent=1)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
