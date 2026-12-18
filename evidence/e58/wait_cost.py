"""Predict exposed CPU wait from E59 and test it on frozen E58 placements."""
import json
from pathlib import Path
import sys

import numpy as np


def features(groups):
    pending = []
    for now, *later in groups:
        following = later[0] if later else []
        yield len(now)+len(following), len(now), len(pending), len(set(now)), len(set(pending))
        pending = following
    assert not pending


def measure(step, layers, slots=None):
    from evidence.e59.handoffs import jobs

    groups = []
    for i, t in enumerate(layers):
        ids = t['topk_ids'].long()
        assert ((ids >= 0) & (ids < 384)).all()
        if slots is not None:
            ids = slots[i, ids]
        groups.append(jobs(ids, t['topk_weights'], i == 39))
    wait = {t['layer']: t['cpu_wait']*1000 for t in step['layers']}
    calls = [(*x, wait[i]) for i, x in enumerate(features(groups))]
    assert len(wait) == len(calls) == 40
    assert sum(r[0] for r in calls) == sum(r[1]+r[2] for r in calls)
    return calls


def predict(train, test, columns):
    rows = train.reshape(-1, train.shape[-1])
    x = np.column_stack((np.ones(len(rows)), rows[:, columns]))
    coef = np.linalg.lstsq(x, rows[:, -1], rcond=None)[0]
    return coef, np.maximum(0, coef[0] + test[:, :, columns] @ coef[1:])


def score(train, test, columns):
    coef, forecast = predict(train, test, columns)
    error = forecast - test[:, :, -1]
    return dict(coefficients_us=coef.tolist(), predicted_us=float(forecast.sum(axis=1).mean()),
                layer_mae_us=float(np.abs(error).mean()),
                step_mae_us=float(np.abs(error.sum(axis=1)).mean()))


def main(root):
    from evidence.e59.handoffs import samples

    for width in (1, 4):
        # Hold out a contiguous half, never random layers of the same step.
        steps = np.asarray([measure(*row) for row in samples(root, width)])
        assert len(steps) == 56
        halves = np.split(steps, 2)
        for held_out in (1, 0):
            train, test = halves[1-held_out], halves[held_out]
            result = dict(manifest=json.loads((root/'manifest.json').read_text())['content_hash'],
                          width=width, held_out=held_out, steps=len(test),
                          routes=int(test[:, :, 0].sum()), wait_us=float(test[:, :, -1].sum(axis=1).mean()))
            for name, columns in [('constant', []), ('current', [0]), ('due', [1, 2]), ('unique', [3, 4])]:
                result[name] = score(train, test, columns)
            print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
