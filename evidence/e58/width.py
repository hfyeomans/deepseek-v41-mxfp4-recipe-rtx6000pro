"""Synthesize aligned batches from E56 traces. These are not live C4 generations."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e56.record import UNSEEN
from evidence.e58.swaps import load, replay


def aligned(tasks, order):
    # One request from each family per batch. Every row has six selections per layer.
    return np.concatenate([np.concatenate([tasks[f'{f}-{i}'][:448] for f, i in zip(UNSEEN, batch)], axis=2)
                           for batch in order])


def main(root):
    tasks, prior, maps, _ = load(root)
    mask = maps['el8']
    single = np.concatenate([t[:448] for t in tasks.values()])
    static = replay(single, mask, prior, 1022, 0, 16)['routes'].sum()
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in UNSEEN], axis=1)
        ids = aligned(tasks, order)
        assert ids.shape == (3584, 40, 24)
        # Same 1,022-step clock as live, then a clock based on 1,024 rows.
        for window, limit, margin in [(1022, 0, 16), (1022, 4, 16), (256, 4, 16), (256, 2, 16)]:
            r = replay(ids, mask, prior, window, limit, margin, spread=True)
            assert r['peak'] <= 1 and (limit or r['routes'].sum() == static)
            print(json.dumps(dict(trial=trial, window=window, limit=limit, margin=margin,
                                  pairs=r['pairs'], cpu=r['routes'].reshape(8, 448).sum(axis=1).tolist(),
                                  touches=int(r['touches'].sum()))))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
