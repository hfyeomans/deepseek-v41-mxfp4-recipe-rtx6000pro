"""Partition four-worker HumanEval generation wall time using E60f client timestamps."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys


def clock(rows, wall):
    events = []
    for r in rows:
        sent, end = r['sent'], r['end']
        first = sent + r['ttft']
        assert sent < first <= end
        events.extend([(sent, 1, 1), (first, 0, -1), (end, -1, 0)])

    events.sort()
    last = events[0][0]
    assert events[-1][0] - last <= wall
    active = waiting = 0
    start_time = four_time = 0.
    for at, arrivals, starts in events:
        if waiting:
            start_time += at - last
        elif active == 4:
            four_time += at - last
        active += arrivals
        waiting += starts
        assert 0 <= active <= 4
        last = at
    return dict(waiting_s=start_time, four_started_s=four_time, other_s=wall-start_time-four_time)


def visible_events(rows):
    """Keep only whole gaps inside four overlapping first-to-last text intervals."""
    starts, ends, gaps = [], [], []
    for i, row in enumerate(rows):
        t = row['sent'] + row['ttft']
        starts.append(t)
        for ordinal, ms in enumerate(row['gaps']):
            after = t + ms / 1000
            gaps.append((i, ordinal, t, after, ms))
            t = after
        # The final usage message can arrive well after the last visible update.
        assert t <= row['end'] + .002
        ends.append(t)
    starts.sort()
    ends.sort()
    for i, ordinal, before, after, ms in gaps:
        # With at most four open requests, all four must have started by
        # 'before' and none can have finished strictly before 'after'.
        if bisect_right(starts, before) - bisect_left(ends, after) == 4:
            yield i, ordinal, before, ms


def load(path):
    report = json.loads((path / 'coding/report.json').read_text())
    manifest = json.loads((path / 'manifest.json').read_text())
    assert not manifest['errors'] and report['evidence']['manifest_hash'] == manifest['content_hash']
    gen = report['generate']
    rows = list(map(json.loads, (path / 'coding-stream.jsonl').read_text().splitlines()))
    samples = list(map(json.loads, (path / 'coding/samples.jsonl').read_text().splitlines()))
    assert gen['concurrency'] == 4 and len(rows) == len(samples) == gen['n'] == 164
    assert sorted((r['ttft'], r['usage']['completion_tokens']) for r in rows) == sorted(
        (r['ttft_s'], r['completion_tokens']) for r in samples)
    return rows, samples, report


def measure(path):
    rows, _, report = load(path)
    wall = report['generate']['wall_s']
    times = clock(rows, wall)
    gaps = [ms for _, _, _, ms in visible_events(rows)]
    return dict(run=path.name, wall_s=wall, **times, visible_c4_gaps=len(gaps),
                mean_gap_ms=mean(gaps), max_gap_ms=max(gaps))


def aligned_events(paths):
    reference = None
    for path in paths:
        rows, samples, report = load(path)
        # The stream recorder and scorer share the exact same TTFT float.
        by_ttft = {s['ttft_s']: s for s in samples}
        assert len(by_ttft) == len(rows)
        tasks = [by_ttft[r['ttft']]['task_id'] for r in rows]
        assert len(set(tasks)) == len(rows)
        replies = {task: (by_ttft[r['ttft']]['text'], r['events'], r['usage']['completion_tokens'])
                   for task, r in zip(tasks, rows)}
        assert all(len(r['gaps']) + 1 == r['events'] for r in rows)
        if reference is None:
            reference = replies
        assert replies == reference, f'{path}: different text, event or token count'
        summary = dict(run=path.name, manifest=report['evidence']['manifest_hash'],
                       wall_s=report['generate']['wall_s'], passed=report['score']['passed'])
        yield summary, {(tasks[i], ordinal): (start, ms) for i, ordinal, start, ms in visible_events(rows)}


def matched_periods(traces):
    """Compare the same updates across launches, even when their start times differ."""
    common = set.intersection(*(set(t) for t in traces))
    assert common
    for index, trace in enumerate(traces):
        groups = defaultdict(list)
        for key in common:
            groups[int(trace[key][0] // 2) * 2].append(key)
        bins = []
        for start, keys in sorted(groups.items()):
            if len(keys) <= 20:
                continue
            durations = [sum(t[k][1] for k in keys) for t in traces]
            bins.append([start, len(keys), round(100 * (durations[index] / median(durations) - 1), 2)])
        yield dict(common=len(common), bins=bins)


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == '--periods':
        summaries, traces = zip(*aligned_events(map(Path, sys.argv[2:])))
        for summary, periods in zip(summaries, matched_periods(traces), strict=True):
            print(json.dumps({**summary, **periods}, allow_nan=False, separators=(',', ':')))
    else:
        for directory in sys.argv[1:]:
            print(json.dumps(measure(Path(directory)), allow_nan=False))
