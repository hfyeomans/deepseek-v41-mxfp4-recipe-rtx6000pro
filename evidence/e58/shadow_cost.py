"""Price immutable KT slots against existing first-reader times, not live TTFT."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.deadline import rollout
from evidence.e58.grouped import completion
from evidence.e58.spares import admit
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def prices(ranks):
    assert sorted(r['rank'] for r in ranks) == [0, 1]
    costs = {}
    for n in (1, 2, 4):
        samples = np.array([r['ms'][str(n)] for r in ranks])
        assert samples.shape == (2, 60) and (samples > 0).all()
        costs[n] = round(np.median(samples.max(axis=0))*1e6)
    return costs


def main(root):
    here = Path(__file__).parent
    rows = [json.loads(s) for s in (here/'versioned.jsonl').read_text().splitlines()]
    assert len({(r['arena_sha256'], r['stride'], r['gpu_bytes']) for r in rows}) == 1
    fit, test = [prices([r for r in rows if r['reverse'] == rev]) for rev in (False, True)]
    with (here/'calibrated.jsonl').open() as f:
        short = [c for c in json.loads(next(f))['curves'] if c['case'] == 'short']
    assert [c['launch'] for c in short] == ['live20', 'live20', 'live21', 'live21']
    # Leave 5 ms of the short-return budget for scheduling and contention.
    deadlines = np.minimum(short[0]['need'], short[1]['need']) + 5_000_000
    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        for cap in (4, 8, 9, 10, 11, 12, 16, 24, 32):
            paid = np.zeros(40, dtype=int)

            def choose(layers, budget, used):
                # Bound the added KT arena at each layer. Keep the existing
                # global limit on the number of outstanding displacements.
                left = cap-used
                allowed = []
                for j, layer in enumerate(layers):
                    if left[layer] > 0:
                        allowed.append(j)
                        left[layer] -= 1
                chosen = admit(layers[allowed], min(budget, 768-used.sum()), used, paid, deadlines, fit, 0)
                return [allowed[j] for j in chosen]

            stats = rollout(ids, maps['el8'], prior, choose)
            assert (paid == stats['pairs']).all() and paid.max() <= cap and paid.sum() <= 768
            assert (completion(paid, fit) <= deadlines).all()
            ready = completion(paid, test)
            waits = [max(0, int((ready-c['need']).max())) for c in short[2:]]
            host = 40*cap*rows[0]['stride'] + 2*int(paid.sum())*rows[0]['gpu_bytes']
            print(json.dumps(dict(trial=trial, cap=cap, routes=ids.size, host_bytes=host,
                                  drain_ns=int(ready[-1]), wait_ns=waits, **stats)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
