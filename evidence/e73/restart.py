"""Replay E56 with clean placement at every prefill and optional count history."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e56.replay import calibration
from evidence.e58.deadline import candidates
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def counts(ids, home):
    flat = ids + np.arange(len(home))[:, None] * home.shape[1]
    return np.bincount(flat.ravel(), minlength=home.size).reshape(home.shape)


def floor(ids, home, first, second, budget=80, cap=11):
    """Lower bound on host selections. Waive eviction losses and all transfer time."""
    early, late = (counts(ids[start:], home) for start in (first, second))
    early[home] = late[home] = 0

    def saved(price):
        # Charge early choices, then refund the whole early budget even if unused.
        gain = np.maximum(early - price, late)
        best = np.partition(gain, -cap, axis=1)[:, -cap:].ravel()
        return int(np.sort(best)[-2 * budget:].sum() + price * budget)

    lo, hi = 0, int((early - late).max())
    while lo < hi:
        mid = (lo + hi) // 2
        if saved(mid + 1) < saved(mid):
            lo = mid + 1
        else:
            hi = mid
    return int(counts(ids, home)[~home].sum()) - saved(lo)


def wave(ids, home, prior, history, first):
    current = home.copy()
    layers = np.arange(len(home))[:, None]
    used = np.zeros(len(home), dtype=int)
    misses = ~current[layers, ids]
    for start in (first, first + 256):
        past = np.concatenate((history, ids[:start]))[-256:]
        proposals = candidates(home, current, counts(past, home), prior)
        step = start
        for layer, hot, cold in zip(*proposals, strict=True):
            if used[layer] == 11:
                continue
            assert not current[layer, hot] and not home[layer, hot]
            assert current[layer, cold] and home[layer, cold]
            current[layer, hot], current[layer, cold] = True, False
            misses[step:, layer] = ~current[layer, ids[step:, layer]]
            used[layer] += 1
            step += 1
            if step == start + 80:
                break
    assert np.array_equal(used, (current & ~home).sum(axis=1))
    assert np.array_equal(used, (home & ~current).sum(axis=1))
    return int(misses.sum()), int(used.sum())


def replay(tasks):
    prior, _, home = calibration()
    rng = np.random.default_rng(58)
    lines = Path('evidence/e58/boundary.jsonl').read_text().splitlines()
    controls = [r for r in map(json.loads, lines) if r['waves'] == 1]
    assert len(controls) == 17
    for trial, control in enumerate(controls):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        static = int(counts(ids, home)[~home].sum())
        assert (trial, ids.size, static) == (control['trial'], control['routes'], control['static'])
        result = dict(trial=trial, routes=ids.size, static=static)
        for policy in ('forget', 'retain', 'early'):
            cpu, pairs, bounds = [], [], []
            history = ids[:0]
            for i, part in enumerate(np.split(ids, 8)):
                first = 0 if policy == 'early' and i else 64
                missed, moved = wave(part, home, prior, history, first)
                cpu.append(missed)
                pairs.append(moved)
                if policy != 'forget':
                    history = part[-256:]
                if policy != 'retain':
                    bounds.append(floor(part, home, first, first + 256))
                    assert bounds[-1] <= missed
                else:
                    assert result['forget']['floor'][i] <= missed
            result[policy] = dict(cpu=cpu, pairs=pairs)
            if bounds:
                result[policy]['floor'] = bounds
        assert sum(result['forget']['cpu']) == control['cpu']
        assert sum(result['forget']['pairs']) == control['moved']
        yield result


if __name__ == '__main__':
    for row in replay(load(Path(sys.argv[1]))[0]):
        print(json.dumps(row, separators=(',', ':')))
