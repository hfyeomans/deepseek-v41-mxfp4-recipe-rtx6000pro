#!/usr/bin/env python3
"""Recompute E64 coding throughput and sensitivity from paired 16-turn blocks."""
import argparse
import json
from itertools import product
from pathlib import Path


def compare(control, candidate, grade):
    n = len(control)
    if n not in (3, 6) or len(candidate) != n or any(len(b['sessions_s']) != 4 for b in control + candidate):
        raise ValueError('Expected three or six paired blocks of four sessions')

    def rate(blocks, indices):
        return 3600 * sum(blocks[i][grade] for i in indices) / sum(blocks[i]['wall_s'] for i in indices)

    def gain(indices):
        return round(100 * (rate(candidate, indices) / rate(control, indices) - 1), 3)

    # Resample the whole four-session block on both builds. Individual turns share the same queue.
    draws = sorted(gain(idx) for idx in product(range(n), repeat=n))
    cut = len(draws) // 40
    faster = sum(y < x for a, b in zip(control, candidate)
                 for x, y in zip(a['sessions_s'], b['sessions_s']))
    seconds = [sum(b['wall_s'] for b in blocks) for blocks in (control, candidate)]
    return dict(correct_h=[round(rate(b, range(n)), 3) for b in (control, candidate)],
                gain_pct=gain(range(n)), time_only_pct=round(100 * (seconds[0] / seconds[1] - 1), 3),
                without_first_pct=gain(range(1, n)), sessions_faster=faster, sessions=4*n,
                draws=len(draws), central_pct=[draws[cut], draws[-1-cut]])


def report(records):
    runs = {}
    for row in records:
        if row['test'] in ('coding', 'groups', 'strict'):
            key = (row['run'], row['clients'], row['test'])
            if key in runs:
                raise ValueError(f'Duplicate record: {key}')
            runs[key] = row
    for pair in records:
        if pair['test'] != 'paired':
            continue
        names = pair['control'], pair['run']
        width = pair['clients']
        left, right = [runs[name, width, 'coding'] for name in names]
        if left['turn_hash'] != right['turn_hash']:
            raise ValueError(f'Different input turns: {names}')
        blocks = [runs[name, width, 'groups']['blocks'] for name in names]
        for run, group in zip((left, right), blocks):
            strict = runs[run['run'], width, 'strict']
            if (run['turns'] != 16*len(group) or sum(b['passed'] for b in group) != run['passed']
                    or sum(b['strict'] for b in group) != strict['passed']
                    or abs(sum(b['wall_s'] for b in group) - run['wall_s']) > .000004):
                raise ValueError(f"Blocks disagree with run: {run['run']}")
        for grade in ('passed', 'strict'):
            yield dict(control=names[0], run=names[1], clients=width, grade=grade, **compare(*blocks, grade))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True, help='New JSONL file')
    args = parser.parse_args()
    results = list(report([json.loads(line) for path in args.evidence for line in path.read_text().splitlines()]))
    if not results:
        parser.error('No paired runs')
    with args.output.open('x') as out:
        for result in results:
            print(json.dumps(result, allow_nan=False), file=out)
