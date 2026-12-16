"""Summarize the E55f screen, or pass a directory of four qualification repeats."""
import json
import sys
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
labels = 'mmap1 packed1 direct1 stage1 stage2 direct2 packed2 mmap2'.split()
if len(sys.argv) == 2:
    root = Path(sys.argv[1])
    labels = 'mmap1 packed1 packed2 mmap2'.split()
trials = {}
prompts = None
configs = None
for label in labels:
    def load(name):
        return json.loads((root / label / (name + '.json')).read_text())

    mf, p, d = load('manifest'), load('prefill'), load('diagnostics')
    assert not mf['errors'] and not mf['recipe']['dirty'] and not mf['overlay']['dirty']
    if len(sys.argv) == 2:
        assert bool(mf['config'].pop('ENGRAM_PACKED_DIR')) == label.startswith('packed')
    identity = (mf['config'], mf['boot_id'], mf['image'], mf['recipe'], mf['overlay'])
    if configs is None:
        configs = identity
    assert configs == identity
    assert p['storage'] == label[:-1]
    rows = p['runs']
    assert len(rows) == 24 and d['release_events'] == 72
    assert len(d['arenas']) == 2 and all(a['resident'] == a['pages'] == 35640000 for a in d['arenas'])
    keys = [(r['pair'], r['target'], r['state'], r['sha256'], r['prompt_tokens'], r['text']) for r in rows]
    if prompts is None:
        prompts = keys
    assert prompts == keys
    for r in rows:
        warm = r['state'] == 'warm'
        if warm:
            assert not r['residual_bytes']
        else:
            assert r['residual_bytes'][-1] == [0, 0]
        assert len(r['before']) == 2
        for s in r['before']:
            assert (s['resident_bytes'] > 0) == (warm and p['storage'] != 'direct')
            assert s['shard'].endswith('.packed') == (p['storage'] == 'packed')
        assert abs(r['prompt_tokens']/r['ttft_s'] - r['prefill_tps']) < 1e-6
    trials[label] = rows
    print(label, 'GiB', round(d['prefill_read_bytes']/2**30, 2), 'faults',
          sum(r['worker_majflt'] for r in d['prefill']), 'p99',
          [round(x, 1) for x in d['join_p99_ms'].values()], 'free', d['free_mib'],
          'swap', d['prefill_deltas'], 'retries', sum(max(0,len(r['residual_bytes'])-1) for r in rows))
    for level in load('decode')['levels']:
        print(' C%d %.2f/%.2f %.2f' % (level['concurrency'], level['median_wall_tps'], level['median_tps'],
                                     median(r['p95_stream_gap_ms'] for r in level['runs'])))
    for state in ('fresh', 'warm', 'evicted'):
        for n in (16384, 32768):
            subset = [r for r in rows if r['state'] == state and r['target'] == n]
            assert len(subset) == (6 if state == 'fresh' else 3)
            print(' ', state, n, '%.3f / %.0f' % tuple(median(r[k] for r in subset) for k in ('ttft_s','prefill_tps')))

for label, rows in trials.items():
    if label.startswith('mmap'):
        continue
    control = trials['mmap' + label[-1]]
    for state in ('fresh', 'warm', 'evicted'):
        indices = [i for i,r in enumerate(rows) if r['state'] == state]
        def change(key, include_original=False):
            def cost(group, i):
                if not include_original:
                    return group[i][key]
                assert i > 0 and group[i-1]['state'] == 'fresh'
                assert all(group[i-1][k] == group[i][k] for k in ('target','pair'))
                return group[i][key] + group[i-1][key]
            return round(median(100*(cost(rows,i)/cost(control,i)-1) for i in indices), 2)
        print(label, state, 'TTFT %', change('ttft_s'), 'read %', change('read_bytes'),
              'faster', sum(rows[i]['ttft_s'] < control[i]['ttft_s'] for i in indices), '/', len(indices),
              'original + edit %', change('ttft_s', True) if state != 'fresh' else '-')
