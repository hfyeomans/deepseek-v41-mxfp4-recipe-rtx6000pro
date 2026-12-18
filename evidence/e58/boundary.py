"""E58l.4: what happens if each clean prefill boundary resets placement?"""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.deadline import rollout
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def one_per_step(future, home):
    # Match each available step to a different CPU expert. Its value is the
    # number of remaining selections including that step. Waive layer caps,
    # ranking windows, eviction losses and the time to do the actual transfer.
    from scipy.optimize import linear_sum_assignment

    hits = np.zeros((len(future), home.size), dtype=np.int32)
    steps = np.arange(len(future))[:, None]
    np.add.at(hits, (steps, future.reshape(len(future), -1)), 1)
    remaining = np.cumsum(hits[::-1, ~home.ravel()], axis=0, dtype=np.int32)[::-1]
    assignment = linear_sum_assignment(remaining, maximize=True)
    return int(remaining[assignment].sum())


def session(ids, home, prior, cap):
    def choose(layers, budget, used):
        chosen = []
        for j, i in enumerate(layers):
            if used[i] < cap:
                used[i] += 1
                chosen.append(j)
                if len(chosen) == budget:
                    break
        return chosen

    result = rollout(ids, home, prior, choose)
    layers = np.arange(len(home))[:, None]
    misses = int((~home[layers, ids]).sum())
    # Grant all future promotion credits at step 64 with perfect knowledge,
    # free demotions and no per-step transfer limit. Keep the layer cap.
    future = ids[64:] + layers * home.shape[1]
    counts = np.bincount(future.ravel(), minlength=home.size).reshape(home.shape)
    top = np.sort(np.where(home, 0, counts))[:, -cap:]
    budget = sum(min(80, len(ids)-t) for t in range(64, len(ids), 256))
    floor = misses - int(np.sort(top.ravel())[-budget:].sum())
    assert floor <= sum(result['cpu']) and sum(result['pairs']) <= budget
    out = dict(static=misses, cpu=sum(result['cpu']), moved=sum(result['pairs']),
               floor=floor, unlimited=misses-int(top.sum()))
    if len(ids) == 448:
        fast = rollout(ids, home, prior, choose, refresh=64)
        out['fast_cpu'] = sum(fast['cpu'])
        out['fast_moved'] = sum(fast['pairs'])
        out['one_per_step'] = misses - one_per_step(future, home)
        assert out['one_per_step'] <= min(out['cpu'], out['fast_cpu'])
    return out


def main(root):
    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    rows = Path(__file__).with_name('shadow-cost.jsonl').read_text().splitlines()
    controls = [r for r in map(json.loads, rows) if r['cap'] == 11]
    assert len(controls) == 17
    for trial, control in enumerate(controls):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        for waves in (1, 2, 4, 8):
            parts = [session(block, maps['el8'], prior, 11) for block in np.split(ids, 8//waves)]
            totals = {key:sum(part[key] for part in parts) for key in parts[0]}
            if waves == 8:
                assert (trial, ids.size, totals['cpu'], totals['moved']) == (
                    control['trial'], control['routes'], sum(control['cpu']), sum(control['pairs']))
            print(json.dumps(dict(trial=trial, waves=waves, routes=ids.size, **totals)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
