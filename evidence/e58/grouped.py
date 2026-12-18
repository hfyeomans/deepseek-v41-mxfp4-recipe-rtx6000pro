"""Screen independent exchanges against the first reader of each layer, not live TTFT."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.deadline import screen
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def timings(ranks, kind):
    assert sorted(r['rank'] for r in ranks) == [0, 1]
    costs = {}
    for size in (1, 2, 4):
        samples = np.array([r['ms'][str(size)][kind] for r in ranks])
        assert samples.shape == (2, 60) and (samples > 0).all()
        costs[size] = round(np.median(samples.max(axis=0)) * 1e6)
    return costs


def completion(pairs, costs):
    # A tail cannot borrow pairs from the next layer to get the full-group rate.
    fours, rest = np.divmod(pairs, 4)
    twos, ones = np.divmod(rest, 2)
    return np.cumsum(fours*costs[4] + twos*costs[2] + ones*costs[1])


def main(root):
    here = Path(__file__).parent
    samples = [json.loads(line) for line in (here/'grouped.jsonl').read_text().splitlines()]
    with (here/'calibrated.jsonl').open() as f:
        short = [c for c in json.loads(next(f))['curves'] if c['case'] == 'short']
    assert [c['launch'] for c in short] == ['live20', 'live20', 'live21', 'live21']
    deadlines = np.minimum.reduce([np.array(c['need']) + c['slack_ns'] for c in short[:2]])
    tasks, prior, maps, _ = load(root)
    arms = ['batched', 'single_stream', 'parallel']
    for kind in arms:
        fit = timings([r for r in samples if r['order'] == arms], kind)
        test = timings([r for r in samples if r['order'] == arms[::-1]], kind)
        limits = np.minimum(768, (deadlines * 4) // fit[4])
        print(json.dumps(dict(kind=kind, fit_ns=fit, test_ns=test, limits=limits.tolist())))
        rng = np.random.default_rng(58)
        for trial in range(17):
            order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
            ids = aligned(tasks, order)
            stats = screen(ids, maps['el8'], prior, limits)
            ready = completion(stats['pairs'], test)
            waits = [max(0, int((ready - c['need']).max())) for c in short[2:]]
            print(json.dumps(dict(kind=kind, trial=trial, routes=ids.size, wait_ns=waits, **stats)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
