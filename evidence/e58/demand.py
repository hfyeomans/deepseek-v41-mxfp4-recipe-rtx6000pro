"""How much of a frozen TP2 map would the next solo request actually touch?"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e56.record import TRAIN
from evidence.e56.replay import G, calibration, trace
from evidence.e58.swaps import load, proposals
from evidence.e58.width import aligned


def layouts(root, paths, perm):
    if paths:
        for path in paths:
            with np.load(path) as data:
                yield Path(path).parent.name, data['slots']
        return

    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    logical = perm.argsort(axis=1)
    for trial in range(17):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        for label, first, limit, cap in [('auto', 384, 2, 1024), ('early', 64, 8, 768)]:
            mask = maps['el8'].copy()
            slots = np.tile(np.arange(mask.shape[1]), (len(mask), 1))
            # Only the final placement matters here. Proposals in one window
            # use disjoint slots, so we can apply the executed prefix together.
            for start in range(first, len(ids), 256):
                recent = ids[max(0, start-256):start] + np.arange(len(mask))[:, None] * mask.shape[1]
                counts = np.bincount(recent.ravel(), minlength=mask.size).reshape(mask.shape)
                moves = proposals(mask, counts, prior, limit, 16)
                n = min(len(moves[0]), 80, cap, len(ids)-start)
                layer, hot, cold = (a[:n] for a in moves)
                mask[layer, hot], mask[layer, cold] = True, False
                p, d = logical[layer, hot], logical[layer, cold]
                slots[layer, p], slots[layer, d] = slots[layer, d], slots[layer, p]
                cap -= n
                if not cap:
                    break
            assert np.array_equal(mask, slots[np.arange(len(mask))[:, None], logical] < G)
            yield f'{label}{trial}', slots


def deadlines(slots, prefill, ids):
    """0 means prefill, 1 means first decode, len(ids)+1 means never used."""
    assert (np.sort(slots, axis=1) == np.arange(slots.shape[1])).all()
    first = np.where(prefill > 0, 0, len(ids)+1)
    layers = np.arange(len(slots))[:, None]
    np.minimum.at(first, (layers, ids), np.arange(1, len(ids)+1)[:, None, None])
    # Restoring whole cycles preserves the bijection. Double the distance
    # covered each round until even the longest possible cycle is covered.
    due, jump = first.copy(), slots
    for _ in range((slots.shape[1]-1).bit_length()):
        due = np.minimum(due, due[layers, jump])
        jump = jump[layers, jump]
    assert (due[layers, slots] == due).all()
    return first, due


def first_returns(slots, first, gpu):
    """Fewest exchanges if unused slots can be reassigned freely within a layer."""
    h2d = ((slots[:, :gpu] >= gpu) & (first[:, :gpu] == 0)).sum(axis=1)
    d2h = ((slots[:, gpu:] < gpu) & (first[:, gpu:] == 0)).sum(axis=1)
    # Each exchange covers at most one demand in each direction in one layer.
    return int(h2d.sum()), int(d2h.sum()), int(np.maximum(h2d, d2h).sum())


def main(root, placements):
    _, perm, served = calibration()
    layers = np.arange(len(perm))[:, None]
    logical = perm.argsort(axis=1)
    traffic = json.loads(Path('evidence/e56/traffic.json').read_text())['runs']
    # Use the 24 requests excluded from the 32-task placement replay.
    requests = {}
    for row in traffic:
        if row['key'].split('-')[0] in TRAIN:
            pre, ids = trace(root, row, perm, served)
            requests[row['key']] = row['prompt_tokens'], pre[layers, perm], logical[layers, ids]
    assert len(requests) == 24
    for label, slots in layouts(root, placements, perm):
        assert slots.shape == perm.shape
        signature = hashlib.sha256(slots.tobytes()).hexdigest()
        home_gpu = np.arange(slots.shape[1]) < G
        to_gpu, to_cpu = home_gpu & (slots >= G), ~home_gpu & (slots < G)
        assert (to_gpu.sum(axis=1) == to_cpu.sum(axis=1)).all()
        results = {}
        for key, (tokens, pre, ids) in requests.items():
            first, due = deadlines(slots, pre, ids)
            assert np.array_equal(np.sort(due[to_cpu]), np.sort(due[to_gpu]))
            h2d, d2h, minimum = first_returns(slots, first, G)
            assert max(h2d, d2h) <= minimum <= (due[to_gpu] == 0).sum()
            results[key] = dict(tokens=tokens, prefill_h2d=h2d, prefill_d2h=d2h, min_pairs=minimum,
                                cycle_pairs={n: int((due[to_gpu] <= n).sum())
                                             for n in (0, 1, 8, 32, 128, len(ids))})
        print(json.dumps(dict(layout=label, map_sha256=signature, all_pairs=int(to_gpu.sum()),
                              requests=results), separators=(',', ':')))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
