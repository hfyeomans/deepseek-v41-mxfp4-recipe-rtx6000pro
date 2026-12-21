"""E62: one static expert owner beyond TP2. Count routes, not elapsed time."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e56.record import UNSEEN
from evidence.e56.replay import G, L
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def costs(ranks, extra):
    cpu = ranks >= G + extra
    worker = (ranks >= G) & ~cpu
    cpu_layers = cpu.any(axis=2)
    worker_layers = worker.any(axis=2)
    # One BF16 activation and one summed response per remote token and layer.
    remote_tokens = worker.reshape(*worker.shape[:2], -1, 6).any(axis=3)
    return dict(cpu_routes=int(cpu.sum()), worker_routes=int(worker.sum()),
                cpu_layers=int(cpu_layers.sum()), worker_layers=int(worker_layers.sum()),
                both_layers=int((cpu_layers & worker_layers).sum()),
                peer_bytes=int(remote_tokens.sum()) * 5120 * 2 * 2)


def main(root):
    tasks, prior, maps, _ = load(root)
    ranks = np.argsort(-prior, axis=1, kind='stable').argsort(axis=1)
    assert np.array_equal(ranks < G, maps['el8'])
    recorded = [json.loads(line) for line in Path('evidence/e58/width.jsonl').read_text().splitlines()]
    controls = {r['trial']: r for r in recorded if not r['limit']}
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in UNSEEN], axis=1)
        batch = aligned(tasks, order)
        assert batch.shape == (3584, L, 24)
        ranks4 = ranks[np.arange(L)[:, None], batch]
        baseline = controls[trial]
        assert (ranks4 >= G).reshape(8, -1).sum(axis=1).tolist() == baseline['cpu']
        assert costs(ranks4, 0)['cpu_layers'] == baseline['touches']
        if not trial:
            ranks1 = ranks4.reshape(3584, L, 4, 6).transpose(0, 2, 1, 3).reshape(-1, L, 6)
        for extra in (0, 90, 100, 120):
            if not trial:
                solo = costs(ranks1, extra)
                print(json.dumps(dict(c=1, extra=extra, steps=len(ranks1), **solo)))
            wave = costs(ranks4, extra)
            assert wave['cpu_routes'] + wave['worker_routes'] == sum(baseline['cpu'])
            assert wave['cpu_layers'] + wave['worker_layers'] - wave['both_layers'] == baseline['touches']
            print(json.dumps(dict(c=4, trial=trial, extra=extra, steps=len(ranks4), **wave)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
