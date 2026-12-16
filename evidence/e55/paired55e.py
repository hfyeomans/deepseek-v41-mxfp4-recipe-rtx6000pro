"""E55e: include the cost of filling the row cache before crediting an edit."""
import json
from pathlib import Path
from statistics import median


def load(label):
    rows = json.loads((Path(__file__).parent / label / 'prefill.json').read_text())['runs']
    assert len(rows) == 24
    for row in rows:
        history = row['residual_bytes']
        if row['state'] == 'warm':
            assert not history and all(s['resident_bytes'] > 0 for s in row['before'])
        else:
            assert history[-1] == [0, 0] and all(s['resident_bytes'] == 0 for s in row['before'])
    print(label, 'eviction retries', sum(max(0, len(r['residual_bytes'])-1) for r in rows))
    return rows


for m, r in [('m1b', 'r1'), ('m2', 'r2')]:
    control, cache = load(m), load(r)
    for a, b in zip(control, cache, strict=True):
        assert all(a[k] == b[k] for k in ('state', 'pair', 'target', 'sha256', 'prompt_tokens', 'text'))
    for state in ('fresh', 'warm', 'evicted'):
        ids = [i for i, row in enumerate(control) if row['state'] == state]
        changes = [100*(cache[i]['ttft_s']/control[i]['ttft_s']-1) for i in ids]
        print(m, r, state, 'median paired TTFT %', round(median(changes), 2),
              'faster', sum(x < 0 for x in changes), 'of', len(ids))
        if state != 'fresh':
            totals = []
            for rows in (control, cache):
                for i in ids:
                    assert i > 0 and rows[i-1]['state'] == 'fresh'
                    assert all(rows[i-1][k] == rows[i][k] for k in ('pair', 'target'))
                totals.append([rows[i-1]['ttft_s'] + rows[i]['ttft_s'] for i in ids])
            print('  base + edit TTFT %', round(median(100*(y/x-1) for x,y in zip(*totals)), 2))
