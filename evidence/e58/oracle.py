"""How much can better ranking alone buy under E58j's one-use deadlines?"""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.swaps import load
from evidence.e58.width import aligned


def max_saved(gains, limits):
    # Earlier deadlines still bind. Later choices can replace weaker ones,
    # but later capacity cannot be spent on already rejected early layers.
    best = []
    for row, limit in zip(gains, limits, strict=True):
        best = sorted([*best, *row], reverse=True)[:limit]
    return int(sum(best))


def main(root):
    with Path(__file__).with_name('calibrated.jsonl').open() as f:
        limits = json.loads(next(f))['limits']
    tasks, _, maps, _ = load(root)
    home = maps['el8']
    layers = np.arange(len(home))[:, None]
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        misses = int((~home[layers, ids]).sum())
        # Keep the 64-step observation period. Then grant all moves at once,
        # perfect knowledge of future routes and zero cost for evictions.
        counts = np.bincount((ids[64:] + layers * home.shape[1]).ravel(), minlength=home.size)
        gains = counts.reshape(home.shape)[~home].reshape(len(home), -1)
        left = misses - np.cumsum(np.sort(gains.ravel())[::-1])
        needed, = np.where(left * 100 < ids.size * 8)
        print(json.dumps(dict(trial=trial, routes=ids.size, static=misses, budget=limits[-1],
                              cap_floor=int(left[limits[-1]-1]), layer_floor=misses-max_saved(gains, limits),
                              min_promotions=int(needed[0]+1))))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
