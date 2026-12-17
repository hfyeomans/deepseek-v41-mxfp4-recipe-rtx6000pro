"""E59: replay the packed el8 D4 split against rank-0 KT output, offline."""
import json
from pathlib import Path
from statistics import mean
import sys

import torch


def jobs(ids, weights, final):
    cold = ids[ids >= 219]
    if final:  # D0: one ordinary job, no next slot.
        return (cold.tolist(),)
    # D4 protects the top two slots per row, then the union across rows.
    # Do not assume CPU topk breaks ties like CUDA at the boundary.
    top = weights.topk(3, dim=1)
    assert (top.values[:, 1] > top.values[:, 2]).all()
    protected = ids.gather(1, top.indices[:, :2])
    now = torch.isin(cold, protected)
    return cold[now].tolist(), cold[~now].tolist()


def job_counts(groups):
    # Compact IDs 0..164 correspond to physical IDs 219..383.
    return dict(
        jobs=len(groups), empty=sum(not g for g in groups),
        routes=sum(map(len, groups)), distinct_per_job_sum=sum(len(set(g)) for g in groups),
        multi_expert=sum(len(set(g)) > 1 for g in groups),
        first_contiguous=sum(i < 302 for g in groups for i in g),
        both_contiguous=sum(len({i < 302 for i in g}) == 2 for g in groups),
        both_striped=sum(len({i % 2 for i in g}) == 2 for g in groups),
    )


def replay(layers):
    eligible = set()
    inherited = 0
    pending = False
    groups = []
    for layer, t in enumerate(layers):
        ids, weights = t['topk_ids'], t['topk_weights']
        assert ids.shape == weights.shape and ids.shape[1] == 6
        assert ((ids >= 0) & (ids < 384)).all()
        tasks = jobs(ids, weights, layer == len(layers) - 1)
        groups.extend(tasks)
        if not any(tasks):
            # A prediction about routes checked against actual KT output, not a
            # proposal to inspect that output on the production critical path.
            assert bool(t['kt_output'].count_nonzero()) == pending
            if pending:
                inherited += 1
            else:
                eligible.add(layer)
        pending = len(tasks) == 2 and bool(tasks[1])
    return eligible, inherited, groups


def samples(root, width):
    manifest = json.loads((root / 'manifest.json').read_text())
    cfg = manifest['config']
    assert cfg['KT_MAX_DEFERRED'] == '4' and cfg['KT_NUM_GPU_EXPERTS'] == '219'
    assert cfg['KT_EXPERT_MAP'].endswith('/expert-map-el8-mix-219.json')
    raw = root / 'raw'
    records = [json.loads(line) for line in (raw / 'timeline-rank0.jsonl').read_text().splitlines()]
    times = {(r['key'], r['n']): r['t0_ns'] for r in records if r['t'] == 'tick'}
    lo, hi = [int((root / f'{edge}{width}').read_text()) for edge in ('start', 'end')]
    key = f'decode:{width}:candidate_all'
    steps = [r for r in records if r['t'] == 'step' and r['key'] == key]
    for index, step in enumerate(steps):
        if not lo <= times[key, step['n']] <= hi:
            continue
        layers = []
        for layer in range(40):
            path = raw / f"dump-rank0-{key.replace(':', '-')}-layer{layer}-{index}.pt"
            r = torch.load(path, weights_only=True, map_location='cpu')
            assert (r['rank'], r['key'], r['layer_idx'], r['num_tokens']) == (0, key, layer, width)
            layers.append(r['tensors'])
        yield step, layers


def main(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    result = {'manifest': manifest['content_hash'], 'widths': {}}
    for width in (1, 4):
        rows = []
        groups = []
        empty_final = 0
        for step, layers in samples(root, width):
            eligible, inherited, tasks = replay(layers)
            assert len(tasks) == 79
            groups.extend(tasks)
            empty_final += not tasks[-1]
            costs = {r['layer']: r['export'] + r['cpu_wait'] for r in step['layers']}
            assert set(costs) == set(range(40))
            empty_ms = sum(costs[i] for i in eligible)
            rows.append((len(eligible), inherited, empty_ms, sum(costs.values()) - empty_ms))
        assert len(rows) == 56
        counts, carried, empty_ms, other_ms = zip(*rows)
        result['widths'][width] = dict(
            steps=len(rows), layers=40 * len(rows), no_current=sum(counts) + sum(carried),
            inherited=sum(carried), eligible=sum(counts), mean_eligible_ms=mean(empty_ms),
            mean_remaining_ms=mean(other_ms), empty_final=empty_final, dispatch=job_counts(groups),
        )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
