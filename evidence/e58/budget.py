"""Optimistic route floor with bounded displacement and one new promotion per step."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.swaps import load
from evidence.e58.width import aligned


def optimistic_misses(ids, initial, budget, window, cap=None):
    offsets = np.arange(len(initial))[:, None] * initial.shape[1]
    misses = 0
    gains = []
    for start in range(0, len(ids), window):
        block = ids[start:start+window]
        counts = np.bincount((block + offsets).ravel(), minlength=initial.size)
        cold = np.sort(counts.reshape(initial.shape)[~initial])[::-1]
        # Free best starting map per block. All later promotions take effect
        # from step one and never evict anything. Spend the cap globally.
        misses += int(cold[budget:].sum())
        gains.extend(cold[budget:budget+len(block)-1].tolist())
    return misses - sum(sorted(gains, reverse=True)[:cap])


def main(root):
    tasks, _, maps, _ = load(root)
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        assert ids.shape == (3584, 40, 24)
        for budget in (62, 128, 256, 512):
            for cap in (None, 1024):
                floors = {w: optimistic_misses(ids, maps['el8'], budget, w, cap) for w in (16, 32, 64, 128)}
                print(json.dumps(dict(trial=trial, budget=budget, cap=cap, routes=ids.size, min_cpu=floors)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
