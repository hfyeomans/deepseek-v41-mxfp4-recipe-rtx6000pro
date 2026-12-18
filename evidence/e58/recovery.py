"""E58i/j: replay a C4 burst and account for the exact permutation left behind."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.swaps import load, proposals
from evidence.e58.width import aligned


def restore_cost(slots, initial):
    # Each slot is named for the checkpoint expert that occupied it at load.
    # A within-tier displacement needs repair but no PCIe transfer.
    home = np.arange(slots.shape[1])
    assert (np.sort(slots, axis=1) == home).all()
    gpu = np.take_along_axis(initial, slots, axis=1)
    cross = int((initial & ~gpu).sum())
    assert cross == (~initial & gpu).sum()
    dirty = slots != home
    lengths = []
    for row, unseen in zip(slots, dirty):
        for start in np.flatnonzero(unseen):
            if not unseen[start]:
                continue
            pos, size = start, 0
            while unseen[pos]:
                unseen[pos] = False
                pos = row[pos]
                size += 1
            assert pos == start and size >= 2
            lengths.append(size)
    return cross, sum(lengths), lengths


def replay_burst(ids, initial, prior, first, cap, limit):
    """Full batches only. `first` counts steps until the first eligible update."""
    layers = np.arange(len(initial))[:, None]
    slots = np.tile(np.arange(initial.shape[1]), (len(initial), 1))
    mask = initial.copy()
    missed = ~mask[layers, ids]
    history = []
    for start in range(first, len(ids), 256):
        # 3,584 solo rows leave 512 in an ineligible, mixed window. The
        # first eligible 1,024-row window excludes those 512 solo rows.
        flat = ids[max(0, start-256):start] + layers * mask.shape[1]
        counts = np.bincount(flat.ravel(), minlength=mask.size).reshape(mask.shape)
        moves = proposals(mask, counts, prior, limit, 16)
        end = min(start+256, len(ids))
        missed[start:end] = ~mask[layers, ids[start:end]]
        budget = min(80, cap-len(history), end-start)
        for step, (layer, hot, cold) in enumerate(zip(*moves), start):
            if step == start+budget:
                break
            assert not mask[layer, hot] and mask[layer, cold]
            slots[layer, [hot, cold]] = slots[layer, [cold, hot]]
            mask[layer, hot], mask[layer, cold] = True, False
            history.append((layer, hot, cold))
            missed[step:end, layer] = ~mask[layer, ids[step:end, layer]]
    assert np.array_equal(mask, np.take_along_axis(initial, slots, axis=1))
    cross, dirty, cycles = restore_cost(slots, initial)
    for layer, hot, cold in reversed(history):
        slots[layer, [hot, cold]] = slots[layer, [cold, hot]]
    assert (slots == np.arange(mask.shape[1])).all()
    stats = dict(moves=len(history), cross_pairs=cross, dirty=dirty,
                 cycles=len(cycles), longest=max(cycles, default=0))
    return missed.sum(axis=(1, 2)), missed.any(axis=2).sum(axis=1), stats


def main(root):
    tasks, prior, maps, _ = load(root)
    reference = [json.loads(line) for line in Path('evidence/e58/width.jsonl').read_text().splitlines()]
    rng = np.random.default_rng(58)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        assert ids.shape == (3584, 40, 24)
        # Check the original E58 width replay against its committed per-batch counts.
        ref, = [r for r in reference if r['trial']==trial and r['window']==256 and r['limit']==2]
        old, touches, stats = replay_burst(ids, maps['el8'], prior, 256, len(ids), 2)
        assert old.reshape(8, 448).sum(axis=1).tolist() == ref['cpu']
        assert stats['moves'] == ref['pairs'] and touches.sum() == ref['touches']
        for first, limit in [(384, 2), (256, 2), (128, 2), (64, 2), (128, 8), (64, 8)]:
            for cap in (1024, 768, 512):
                lost, hits, stats = replay_burst(ids, maps['el8'], prior, first, cap, limit)
                print(json.dumps(dict(trial=trial, first_rows=first*4, limit=limit, cap=cap,
                                      cpu=lost.reshape(8, 448).sum(axis=1).tolist(),
                                      touches=int(hits.sum()), **stats)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
