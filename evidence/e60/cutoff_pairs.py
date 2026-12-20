"""E60e: compare identical batches between cutoffs and within each cutoff. PYTHONPATH=scripts."""
import argparse
import json
from pathlib import Path
from statistics import median

from short import check_shape


def batch(row, cutoff):
    requests = row['requests']
    lengths = [r['prompt_tokens'] for r in requests]
    assert len(requests) == row['width'] and lengths == row['lengths']
    assert sum(lengths[-3:]) == row['size']
    assert all(r['completion'] == row['limit'] for r in requests)
    check_shape(lengths, '\n'.join(row['trace']), False, cutoff)
    start = min(r['sent_ms'] for r in requests)
    last = max(r['sent_ms'] + r['ttft_ms'] for r in requests)
    finish = max(r['sent_ms'] + r['total_ms'] for r in requests)
    assert start < last < finish
    return dict(prompt=[r['prompt_hash'] for r in requests], reply=[r['output_hash'] for r in requests],
                last=last-start, post=finish-last, wall=finish-start)


def load(path, stage):
    manifest = json.loads((path / 'manifest.json').read_text())
    cutoff = int(manifest['config']['KT_GPU_PREFILL_MIN_TOKENS'])
    assert not manifest['errors'] and cutoff == (1024 if path.name.startswith('stock') else 896)
    report = json.loads((path / f'{stage}.json').read_text())
    assert report['evidence']['manifest_hash'] == manifest['content_hash']
    records = {}
    with (path / f'{stage}.jsonl').open() as f:
        for row in map(json.loads, f):
            key = tuple(row[k] for k in ('limit', 'size', 'width', 'family', 'index'))
            assert key not in records
            records[key] = batch(row, cutoff)
    assert report['batches'] == len(records) == {'timing': 400, 'long': 36}[stage]
    return records


def compare(a, b, limit):
    assert a.keys() == b.keys() and all(a[k]['prompt'] == b[k]['prompt'] for k in a)
    stats = {}
    for group, sizes in [('895', [895]), ('affected', [960] if limit == 512 else [896, 960, 1023]),
                         ('1024', [1024])]:
        for width in (1, 4):
            keys = [(limit, n, width, family, i) for n in sizes for family in ('code', 'prose')
                    for i in range(3 if limit == 512 else 10)]
            same = [sum(a[k]['reply'][j] == b[k]['reply'][j] for k in keys) for j in range(width)]
            changes = {m+'_pct': round(median(100 * (b[k][m]/a[k][m] - 1) for k in keys), 3)
                       for m in ('last', 'post', 'wall')}
            stats[f'c{width}_{group}'] = dict(n=len(keys), same_first=same[0],
                                               same_followers=sum(same[1:]), **changes)
    return stats


if __name__ == '__main__':
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('timing', 'long'))
    stage = parser.parse_args().stage
    first, second = (1, 2) if stage == 'timing' else (5, 6)
    arms = [f'stock{first}', f'low{first}', f'low{second}', f'stock{second}']
    runs = {arm: load(Path('results/e60e') / arm, stage) for arm in arms}
    for i, j in [(0, 1), (3, 2), (0, 3), (1, 2)]:
        left, right = arms[i], arms[j]
        for limit in ([16, 256] if stage == 'timing' else [512]):
            stats = compare(runs[left], runs[right], limit)
            print(json.dumps(dict(pair=[left, right], limit=limit, stats=stats),
                             allow_nan=False, separators=(',', ':')))
