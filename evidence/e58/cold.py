"""E58: how much does the length of a fresh C1 session matter?"""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e56.record import UNSEEN
from evidence.e58.swaps import load, replay


def totals(routes):
    # Preserve each family total in each eight-request session.
    return routes.reshape(4, 2, 4, 448).sum(axis=(1, 3)).tolist()


def main(root):
    tasks, prior, maps, _ = load(root)
    # Each block starts with Python, Rust, Go and math, then repeats once.
    # Match the live batch length using only observed decode selections.
    blocks = [np.concatenate([tasks[f'{f}-{i}'][:448] for i in (n, n+1) for f in UNSEEN])
              for n in range(0, 8, 2)]
    mask = maps['el8']
    ids = np.concatenate(blocks)
    static = totals(replay(ids, mask, prior, 1022, 0, 0)['routes'])
    for window, margin in [(1022, 16), (511, 16), (256, 16), (128, 16),
                           (511, 8), (256, 4), (128, 2),
                           (128, 4), (128, 6), (128, 8), (128, 10), (128, 12), (128, 14)]:
        continuous = replay(ids, mask, prior, window, 4, margin, spread=True)
        cold = [replay(b, mask, prior, window, 4, margin, spread=True) for b in blocks]
        assert np.array_equal(cold[0]['routes'], continuous['routes'][:len(blocks[0])])
        print(json.dumps(dict(window=window, margin=margin, family_order=UNSEEN, static=static,
                              cold=totals(np.concatenate([r['routes'] for r in cold])),
                              carry=totals(continuous['routes']), cold_pairs=[r['pairs'] for r in cold],
                              carry_pairs=continuous['pairs'])))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
