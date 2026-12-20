"""E60f.4: match both GPU ranks by replay ID, then compare the same C4 steps."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy
from statistics import mean

from compaction import activity

reporter = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/kt-timeline-report.py'))


def ticks_and_samples(path, rank):
    ticks, steps = {}, {}
    with (path / f'timeline-rank{rank}.jsonl').open() as f:
        for r in map(json.loads, f):
            if not r['key'].startswith('decode:4:'):
                continue
            # The sequence can cross a graph boundary. Each graph counts from zero.
            n = (r['key'], r['n'])
            if r['t'] == 'tick':
                assert n not in ticks
                ticks[n] = r['t0_ns'] / 1e9
            else:
                assert r['t'] == 'step' and r['rank'] == rank and n in ticks and n not in steps
                b = reporter['step_buckets'](r)
                assert b['_n_layers'] == 40 and abs(b['_gpu_sum_ms'] - b['_gpu_span_ms']) < .001
                ms = {k: b[k] for k in reporter['GPU_BUCKETS']}
                ms['span'] = b['_gpu_span_ms']
                steps[n] = (ticks[n] + b['_host_step_ms'] / 1000, ms)
    return ticks, steps


def samples(path):
    a, left = ticks_and_samples(path, 0)
    b, right = ticks_and_samples(path, 1)
    assert left and left.keys() == right.keys() and list(a) == list(b)
    for n in a:
        begin = min(a[n], b[n])
        if n in left:
            yield n, begin, max(left[n][0], right[n][0]), [left[n][1], right[n][1]]
        else:
            yield n, begin, None, None


def differences(observations):
    groups = defaultdict(lambda: defaultdict(list))
    for index, state, values in observations:
        groups[index][state].append(values)
    paired = [g for g in groups.values() if g['busy'] and g['quiet']]
    out = dict(positions=len(paired), counts=Counter(state for _, state, _ in observations))
    # A quiet-only trace measures normal waits, never the cost of a scan.
    times = out if paired else out.setdefault('unpaired_ms', {})
    for state in ('quiet', 'busy'):
        positions = paired or [g for g in groups.values() if g[state]]
        if not positions:
            continue
        # Equal weight per position. Means preserve the time budget on each rank.
        times[state] = [{k: round(mean(mean(v[rank][k] for v in g[state]) for g in positions), 5)
                         for k in positions[0][state][0][rank]} for rank in (0, 1)]
    if paired:
        out['delta_ms'] = [{k: round(b[k] - a[k], 5) for k in a} for a, b in zip(out['quiet'], out['busy'])]
    return out


def summarize(path, kernel):
    m = json.loads((path / 'manifest.json').read_text())
    r = json.loads((path / 'replay.json').read_text())
    assert not m['errors'] and m['content_hash'] == r['evidence']['manifest_hash']
    assert m['config']['KT_TIMELINE'] == '1'
    trace = list(samples(path / 'raw'))
    observations, sizes = [], []
    for trial in r['repeats']:
        rows = trial['rows']
        if not trial['matched'] or [v['output'] for v in rows] != r['reference']:
            continue
        if not all(v['events'] == 512 for v in rows):
            continue
        start = trial['boot_s']
        offset = trial['start'] - start
        stop = start + max(v['last'] for v in rows)
        ticks = [s for s in trace if start <= s[1] < stop]
        assert len(ticks) >= 496
        sizes.append(len(ticks))
        for index, ((key, _), begin, end, values) in enumerate(ticks[16:496], 16):
            if values is None:
                continue
            assert start + max(v['first'] for v in rows) < begin < end < start + min(v['last'] for v in rows)
            observations.append(((key, index), activity(kernel, begin + offset, end + offset), values))
    return dict(run=path.name, manifest=m['content_hash'], ticks=sizes, **differences(observations))


if __name__ == '__main__':
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('launch', type=Path)
    args = parser.parse_args()
    with args.samples.open() as f:
        kernel = list(map(json.loads, f))
    print(json.dumps(summarize(args.launch, kernel), allow_nan=False, indent=2))
