"""E58i/j: restrict live proposals by the time available to undo them per layer."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.swaps import load, proposals
from evidence.e58.width import aligned


def candidates(home, current, counts, prior):
    # Exclude both ends of any previous swap. Each pair can now return
    # directly to its original slots without repairing a longer cycle.
    score = counts.copy()
    score[home & ~current] = -1
    score[~home & current] = counts.max() + 1
    limit = min(8, home.sum(axis=1).min(), (~home).sum(axis=1).min())
    return proposals(current, score, prior, limit=limit, margin=16)


def reserve(layers, used, limits, budget):
    """Admit in gain order. A move at i consumes one slot at every deadline >= i."""
    free = limits - used.cumsum()
    chosen = []
    for index, layer in enumerate(layers):
        if len(chosen) == budget:
            break
        if free[layer:].min() > 0:
            free[layer:] -= 1
            used[layer] += 1
            chosen.append(index)
    return chosen


def rollout(ids, home, prior, choose, *, refresh=256):
    layers = np.arange(len(home))[:, None]
    used = np.zeros(len(home), dtype=int)
    current = home.copy()
    missed = ~current[layers, ids]
    for start in range(64, len(ids), refresh):
        recent = ids[max(0, start-256):start] + layers * home.shape[1]
        counts = np.bincount(recent.ravel(), minlength=home.size).reshape(home.shape)
        layer, hot, cold = candidates(home, current, counts, prior)
        end = min(len(ids), start + refresh)
        chosen = choose(layer, min(80, end-start), used)
        missed[start:end] = ~current[layers, ids[start:end]]
        for step, j in enumerate(chosen, start):
            i, h, c = layer[j], hot[j], cold[j]
            assert not current[i,h] and not home[i,h] and current[i,c] and home[i,c]
            current[i,h], current[i,c] = True, False
            missed[step:end, i] = ~current[i, ids[step:end, i]]
    assert np.array_equal((home & ~current).sum(axis=1), used)
    assert np.array_equal((~home & current).sum(axis=1), used)
    return dict(cpu=missed.sum(axis=(1,2)).reshape(-1,448).sum(axis=1).tolist(),
                touches=int(missed.any(axis=2).sum()), pairs=used.tolist())


def screen(ids, home, prior, limits):
    stats = rollout(ids, home, prior, lambda layers, budget, used: reserve(layers, used, limits, budget))
    assert (np.cumsum(stats['pairs']) <= limits).all()
    return stats


def main(root):
    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        assert ids.shape == (3584, 40, 24)
        # 10 ms visible delay plus hypothetical prefill overlap. Compare
        # against the same total allowance with no intermediate deadlines.
        for pair_us in (250, 500, 1000):
            for layer_us in (2500, 5000):
                limits = np.minimum(768, (10000 + np.arange(40)*layer_us) // pair_us)
                for bounded in (False, True):
                    schedule = limits if bounded else np.full(40, limits[-1])
                    stats = screen(ids, maps['el8'], prior, schedule)
                    wait = np.cumsum(stats['pairs'])*pair_us - np.arange(40)*layer_us
                    print(json.dumps(dict(trial=trial, pair_us=pair_us, layer_us=layer_us,
                                          bounded=bounded, wait_us=int(wait.max()), **stats)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
