"""Paired order and length perturbations for the E58 staggered candidate."""
import json
from pathlib import Path
import sys

import numpy as np

from swaps import load, replay


def main(root):
    from evidence.e56.record import UNSEEN

    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    windows = (896, 1022, 1024, 1152)
    for trial in range(64):
        keys = rng.permutation(list(tasks))
        families = np.array([UNSEEN.index(k.split('-')[0]) for k in keys])
        for mode, sizes in [('full', np.full(len(keys), 511)), ('prefix', rng.integers(256, 512, len(keys)))]:
            ids = np.concatenate([tasks[k][:n] for k, n in zip(keys, sizes)])
            labels = np.repeat(families, sizes)
            base = replay(ids, maps['el8'], prior, 511, 0, 0)['routes']
            totals = np.bincount(labels, weights=base)
            assert totals.sum() == base.sum()
            for window in windows:
                r = replay(ids, maps['el8'], prior, window, 4, 16, spread=True)
                counts = np.bincount(labels, weights=r['routes'])
                assert counts.sum() == r['routes'].sum() and r['peak'] == 1
                worse = [f for f, delta in zip(UNSEEN, counts-totals) if delta > 0]
                print(json.dumps(dict(trial=trial, mode=mode, window=window, steps=len(ids),
                                      el8=int(totals.sum()), routes=int(counts.sum()),
                                      worse=worse, pairs=r['pairs'])))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
