"""E58j: grant a global pool of free returns. No memory is allocated on GPUs."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.deadline import rollout, screen
from evidence.e58.grouped import completion
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def exposed(pairs, slots):
    # Keep the originals for the earliest displaced pairs, once per model.
    return np.diff(np.maximum(0, np.cumsum(pairs) - slots), prepend=0)


def copy_floor(ids, home, warmup, budgets):
    layers = np.arange(len(home))[:, None]
    misses = (~home[layers, ids]).sum()
    future = ids[warmup:] + layers * home.shape[1]
    counts = np.bincount(future.ravel(), minlength=home.size).reshape(home.shape)
    gains = np.sort(counts[~home])[::-1]
    return (misses - np.r_[0, gains.cumsum()][budgets]).tolist()


def admit(layers, budget, used, paid, deadlines, costs, slots):
    # Costs for the first, second, third and fourth pair in a layer's group.
    one, two, four = costs[1], costs[2], costs[4]
    marginal = [one, two - one, one, four - two - one]
    slack = deadlines - completion(paid, costs)
    remaining = slots - (used - paid).sum()
    chosen = []
    for j, layer in enumerate(layers):
        if len(chosen) == budget:
            break
        debit = marginal[paid[layer] % 4]
        if slack[layer:].min() >= debit:
            slack[layer:] -= debit
            paid[layer] += 1
        elif remaining > 0:
            remaining -= 1
        else:
            continue
        used[layer] += 1
        chosen.append(j)
    return chosen


def main(root):
    here = Path(__file__).parent
    rows = [json.loads(s) for s in (here/'group-cost.jsonl').read_text().splitlines()]
    spec, *control = [r for r in rows if r['kind'] == 'parallel']
    fit = {int(k): v for k, v in spec['fit_ns'].items()}
    costs = {int(k): v for k, v in spec['test_ns'].items()}
    limits = np.array(spec['limits'])
    with (here/'calibrated.jsonl').open() as f:
        short = [c for c in json.loads(next(f))['curves'] if c['case'] == 'short']
    assert [c['launch'] for c in short] == ['live20', 'live20', 'live21', 'live21'] and len(control) == 17
    train = np.minimum(short[0]['need'], short[1]['need'])
    tasks, prior, maps, _ = load(root)
    home = maps['el8']
    budgets = [0, 9, 165, 174, 330]
    rng = np.random.default_rng(58)
    for trial, ref in enumerate(control):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        for slots, floor in zip(budgets, copy_floor(ids, home, 64, budgets), strict=True):
            for slack_ms in (None, 10, 5):
                if slack_ms is None:
                    stats = screen(ids, home, prior, limits + slots)
                    paid = exposed(stats['pairs'], slots)
                    assert (paid.cumsum() <= limits).all()
                else:
                    deadlines = train + slack_ms * 1_000_000
                    paid = np.zeros_like(limits)
                    choose = partial(admit, paid=paid, deadlines=deadlines, costs=fit, slots=slots)
                    stats = rollout(ids, home, prior, choose)
                    assert (completion(paid, fit) <= deadlines).all()
                assert (paid <= stats['pairs']).all() and sum(stats['pairs']) - paid.sum() <= slots
                ready = completion(paid, costs)
                waits = [max(0, int((ready - c['need']).max())) for c in short[2:]]
                row = dict(kind='parallel', trial=trial, routes=ids.size, wait_ns=waits, **stats)
                if not slots and slack_ms is None:
                    assert row == ref
                print(json.dumps(dict(**row, backups=slots, paid=paid.tolist(),
                                      marginal_ms=slack_ms, copy_only_floor=floor)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
