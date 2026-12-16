"""E58 offline placement screen. Only the raw-trace loader needs torch."""
import json
from pathlib import Path
import sys

import numpy as np


def proposals(mask, counts, prior, limit, margin):
    # Keep ties resident. Among equally used residents evict the weakest prior.
    promote = np.lexsort((-prior, -counts, mask), axis=1)[:, :limit]
    evict = np.lexsort((prior, counts, ~mask), axis=1)[:, :limit]
    layers = np.arange(len(mask))[:, None]
    gain = counts[layers, promote] - counts[layers, evict]
    layer, pair = np.nonzero(gain >= max(1, margin))
    order = np.argsort(-gain[layer, pair], kind='stable')
    layer, pair = layer[order], pair[order]
    return layer, promote[layer, pair], evict[layer, pair]


def replay(ids, initial, prior, window, limit, margin, spread=False):
    mask = initial.copy()
    layers = np.arange(len(mask))[:, None]
    routes = np.empty(len(ids), dtype=np.int32)
    touches = np.empty_like(routes)
    pairs = boundaries = peak = 0
    for start in range(0, len(ids), window):
        span = slice(start, start + window)
        missed = ~mask[layers, ids[span]]
        if limit and start:
            flat = ids[start-window:start] + layers * mask.shape[1]
            counts = np.bincount(flat.ravel(), minlength=mask.size).reshape(mask.shape)
            layer, promote, evict = proposals(mask, counts, prior, limit, margin)
            if spread:
                moved = min(len(layer), len(missed))
                for t in range(moved):
                    l = layer[t]
                    mask[l, promote[t]] = True
                    mask[l, evict[t]] = False
                    # The new placement only applies from this step onward.
                    missed[t:, l] = ~mask[l, ids[span][t:, l]]
                boundaries += moved
                peak = max(peak, int(moved > 0))
            else:
                mask[layer, promote] = True
                mask[layer, evict] = False
                missed = ~mask[layers, ids[span]]
                moved = len(layer)
                boundaries += int(moved > 0)
                peak = max(peak, moved)
            pairs += moved
            assert np.array_equal(mask.sum(axis=1), initial.sum(axis=1))
        routes[span] = missed.sum(axis=(1, 2))
        touches[span] = missed.any(axis=2).sum(axis=1)
    return dict(routes=routes, touches=touches, pairs=pairs, boundaries=boundaries, peak=peak)


def load(root):
    from evidence.e56.replay import calibration, trace, metric, G
    from evidence.e56.record import UNSEEN

    source = Path('evidence/e56')
    prior, perm, served = calibration()
    maps = {'el8': served}
    for name in ('balanced', 'blend'):
        gpu = json.loads((source / f'{name}.json').read_text())['gpu']
        mask = np.zeros_like(served)
        for i, layer in enumerate(mask):
            layer[gpu[str(i)]] = True
        assert (mask.sum(axis=1) == G).all()
        maps[name] = mask

    scores = json.loads((source / 'scores.json').read_text())
    runs = {r['key']: r for r in json.loads((source / 'traffic.json').read_text())['runs']}
    tasks = {}
    for family in UNSEEN:
        for i in range(8):
            key = f'{family}-{i}'
            _, ids = trace(root, runs[key], perm, served)
            assert len(ids) == 511
            for name, mask in maps.items():
                for field, value in metric(ids, mask).items():
                    assert scores[key][name][field] == value
            tasks[key] = ids
    return tasks, prior, maps, scores


def main(root):
    from evidence.e56.record import UNSEEN

    tasks, prior, maps, scores = load(root)
    grouped = list(tasks)
    alternating = [f'{family}-{i}' for i in range(8) for family in UNSEEN]
    assert sorted(grouped) == sorted(alternating)
    policies = [(w, k, m) for w in (128, 256, 511, 1022) for k in (2, 4) for m in (0, 16)]
    for order, keys in [('alternating', alternating), ('grouped', grouped)]:
        ids = np.concatenate([tasks[key] for key in keys])
        for name, mask in maps.items():
            grid = [(511, 0, 0, False)]
            if name != 'balanced':
                grid.extend((*p, False) for p in policies)
            if name == 'el8':
                grid.extend((*p, True) for p in policies)
            for window, limit, margin, spread in grid:
                r = replay(ids, mask, prior, window, limit, margin, spread)
                routes = r['routes'].reshape(len(keys), 511).sum(axis=1)
                layers = r['touches'].reshape(len(keys), 511).sum(axis=1)
                if not limit:
                    for i, key in enumerate(keys):
                        assert routes[i] == scores[key][name]['cpu_routes']
                        assert layers[i] == scores[key][name]['cpu_layers']
                by_family = {f: int(sum(v for v, key in zip(routes, keys) if key.startswith(f+'-')))
                             for f in UNSEEN}
                print(json.dumps(dict(order=order, start=name, window=window, limit=limit,
                                      spread=spread, peak=r['peak'],
                                      margin=margin, pairs=r['pairs'], boundaries=r['boundaries'],
                                      steps=len(ids), cpu_routes=by_family, cpu_layers=int(layers.sum()))))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
