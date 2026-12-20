"""E60f.3: match Linux compaction CPU time to visible TP2 decode, within a launch."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, pairwise
import json
from pathlib import Path
from statistics import mean, median


def node_score(normal):
    # This host: 4 KiB pages, PMD order 9. Both DMA zones round to zero
    # after weighting by present pages (Linux 7.2.6, mm/compaction.c).
    pages = [n << order for order, n in enumerate(normal)]
    zone = 100 * sum(pages[:9]) // sum(pages) if any(pages) else 0
    return zone * 66_573_232 // (66_573_232 + 368_037 + 3_999 + 1)


def activity(samples, start, end):
    # Use every interval touching the work, including both partial edges.
    left = bisect_right(samples, start, key=lambda r: r['t']) - 1
    right = bisect_left(samples, end, key=lambda r: r['t'])
    if left < 0 or right == len(samples):
        return 'uncovered'
    fractions = []
    for a, b in pairwise(samples[left:right+1]):
        dt = b['boot_s'] - a['boot_s']
        if not 0 < dt < 1.1 or abs(dt - (b['t'] - a['t'])) > .01:
            return 'uncovered'
        cpu = b['threads']['kcompactd0'][1] - a['threads']['kcompactd0'][1]
        assert cpu >= 0
        fractions.append(cpu / (dt * 1e9))
    if min(fractions) >= .80:
        return 'busy'
    return 'quiet' if max(fractions) <= .05 else 'mixed'


def compare(observations):
    groups = defaultdict(lambda: defaultdict(list))
    for state, key, value in observations:
        groups[key][state].append(value)
    return [round(100 * (median(g['busy']) / median(g['quiet']) - 1), 3)
            for g in groups.values() if g['busy'] and g['quiet']]


def position(trial):
    # One observation per block, not four independent observations of one batch.
    times = [list(accumulate((g/1000 for g in row['gaps_ms']), initial=row['first']))
             for row in trial['rows']]
    assert len(times) == 4 and all(len(t) == 512 for t in times)
    for i in range(16, 496, 32):
        start = min(t[i] for t in times)
        end = max(t[i+32] for t in times)
        if start >= max(t[0] for t in times) and end <= min(t[-1] for t in times):
            ms = mean(t[i+32] - t[i] for t in times) * 1000 / 32
            yield i, trial['start'] + start, trial['start'] + end, ms


def transitions(trials):
    # Normalize each position separately before comparing two sides of an edge.
    quiet = defaultdict(list)
    for blocks in trials:
        for i, _, _, state, ms in blocks:
            if state == 'quiet':
                quiet[i].append(ms)
    baseline = {i: median(values) for i, values in quiet.items()}
    ratios = {'busy': [], 'quiet': []}
    onset, recovery = [], []
    for blocks in trials:
        values = []
        for i, _, _, state, ms in blocks:
            if i not in baseline or state not in ratios:
                values.append((state if state == 'mixed' else 'uncovered', None))
                continue
            ratio = ms / baseline[i]
            values.append((state, ratio))
            ratios[state].append(ratio)
        # Stay inside one batch. Allow at most two mixed blocks at the edge.
        for j in range(1, len(values) - 2):
            before = values[j][0]
            if before not in ratios or values[j-1][0] != before:
                continue
            k = j + 1
            while k < len(values) and values[k][0] == 'mixed':
                k += 1
            if k > j + 3 or k + 1 >= len(values) or blocks[k+1][0] - blocks[j-1][0] != 32 * (k+2-j):
                continue
            after = values[k][0]
            if after not in ratios or after == before or values[k+1][0] != after:
                continue
            left = mean([values[j-1][1], values[j][1]])
            right = mean([values[k][1], values[k+1][1]])
            if before == 'quiet':
                onset.append(round(100 * (right / left - 1), 3))
            else:
                recovery.append(round(100 * (left / right - 1), 3))
    return dict(onset_pct=onset, recovery_pct=recovery,
                **{f'slow_{s}': [sum(v >= 1.05 for v in r), len(r)] for s, r in ratios.items()})


def replay(report, kernel):
    observations = []
    retained = []
    prompts = [r['prompt'] for r in report['repeats'][0]['rows']]
    for trial in report['repeats']:
        rows = trial['rows']
        assert [r['prompt'] for r in rows] == prompts
        if not trial['matched'] or [r['output'] for r in rows] != report['reference']:
            continue
        if not all(r['events'] == 512 for r in rows):
            continue
        blocks = []
        for i, start, end, ms in position(trial):
            state = activity(kernel, start, end)
            observations.append((state, i, ms))
            blocks.append([i, round(start, 3), round(end, 3), state, round(ms, 4)])
        retained.append(blocks)
    return dict(attempts=len(report['repeats']), identical=len(retained),
                counts=Counter(s for s, _, _ in observations), pct=compare(observations),
                **transitions(retained), blocks=retained)


def locality(report, kernel):
    trials = [t for t in report['trials'] if t['matched']]
    assert len(trials) == 40
    out = dict(split=len(report['trials']) - len(trials))
    for width in (2, 4):
        states = []
        times = defaultdict(dict)
        hashes = defaultdict(lambda: defaultdict(set))
        for t in trials:
            if t['width'] != width:
                continue
            rows = sorted(t['rows'], key=lambda r: r['seed'])
            assert len(rows) == width and all(r['usage']['completion_tokens'] == 256 for r in rows)
            key = (t['offset'], t['seed'], tuple(r['sha'] for r in rows))
            first = max(r['first'] for r in rows)
            last = min(r['first'] + sum(r['gaps']) / 1000 for r in rows)
            state = activity(kernel, t['start'] + first, t['start'] + last)
            states.append((state, key, last - first))
            hashes[key][state].add(tuple(sorted(t['output_hashes'].items())))
            times[key][t['label']] = last - first
        assert len(times) == 4 and all(set(g) == {'00', '01', '10', '11', 'auto'} for g in times.values())
        out[f'c{width}'] = dict(counts=Counter(s for s, _, _ in states), pct=compare(states),
            identical=sum(len(h['busy'] & h['quiet']) for h in hashes.values()),
            placement_pct={label: round(median(100*(g[label]/g['auto']-1) for g in times.values()), 3)
                           for label in ('00', '01', '10', '11')})
    return out


def summarize(path, kernel):
    stage = path.name.split('-')[0]
    report = json.loads((path / f'{stage}.json').read_text())
    manifest = json.loads((path / 'manifest.json').read_text())
    assert not manifest['errors'] and manifest['content_hash'] == report['evidence']['manifest_hash']
    start, end = (float((path / f'{stage}.{k}').read_text()) for k in ('start', 'end'))
    samples = [s for s in kernel if start <= s['t'] <= end]
    assert all(s['proactiveness'] == 20 for s in samples)
    a, b = samples[0], samples[-1]
    assert 0 <= a['t']-start < 1.1 and 0 <= end-b['t'] < 1.1
    vm = {k: b['vm'][k] - a['vm'][k] for k in ('compact_daemon_wake', 'compact_stall',
          'compact_daemon_migrate_scanned', 'pgmigrate_success', 'pgmigrate_fail', 'pswpin', 'pswpout')}
    details = {'locality': locality, 'replay': replay}[stage](report, kernel)
    return dict(run=path.name, manifest=manifest['content_hash'], score=[node_score(s['normal']) for s in (a, b)],
                daemon_s=round((b['threads']['kcompactd0'][1]-a['threads']['kcompactd0'][1])/1e9, 3),
                vm=vm, **details)


if __name__ == '__main__':
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('launches', type=Path, nargs='+')
    args = parser.parse_args()
    with args.samples.open() as f:
        kernel = list(map(json.loads, f))
    assert all(a['t'] < b['t'] for a, b in pairwise(kernel))
    for path in args.launches:
        print(json.dumps(summarize(path, kernel), allow_nan=False, separators=(',', ':')))
