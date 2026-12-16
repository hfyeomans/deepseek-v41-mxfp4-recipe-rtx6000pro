"""Verify the E55g replay matrix and compare at the request boundary, not just after dequeue."""
import itertools
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('adaptive')
matrix = set(itertools.product(range(3), (16384, 32768), (0, 1, 3, 4), ('fresh', 'warm', 'evicted')))
control = None
work = None
trials = {}
for label in ('off1', 'on1', 'on2', 'off2'):
    def load(name):
        return json.loads((root / label / (name + '.json')).read_text())

    m, p, d = load('manifest'), load('prefill'), load('diagnostics')
    enabled = label.startswith('on')
    assert int(m['config'].pop('ENGRAM_ADMISSION_PREFETCH')) == enabled
    assert m['config']['ENGRAM_PACKED_DIR'] and p['storage'] == 'packed'
    assert not m['errors'] and not m['recipe']['dirty'] and not m['overlay']['dirty']
    identity = [m[k] for k in ('config','boot_id','image','recipe','overlay')]
    if control is None:
        control = identity
    assert identity == control
    assert len(d['arenas']) == 2 and all(a['resident'] == a['pages'] == 35640000 for a in d['arenas'])
    assert d['release_events'] == 192 and load('verify')['pass']
    rows = p['runs']
    assert len(rows) == len(matrix)
    keys = [(r['pair'],r['target'],r['active'],r['state']) for r in rows]
    assert set(keys) == matrix
    replay = []
    for r, t, key in zip(rows, d['prefill'], keys, strict=True):
        peers = r['peers']
        assert r['active'] == len(peers) == t['active']
        assert key == (t['pair'],t['target'],t['active'],t['state'])
        assert t['adopted'] == (4 if enabled and len(peers)==4 else 0)
        assert 0 <= t['ready'] <= t['adopted']
        assert len(t['selected_s']) == 2 and all(0 < v < r['ttft_s'] for v in t['selected_s'])
        assert abs(r['prefill_tps']*r['ttft_s']-r['prompt_tokens']) < 1e-5
        assert len(r['before']) == 2 and all(s['shard'].endswith('.packed') and
            (s['resident_bytes'] > 0) == (r['state']=='warm') for s in r['before'])
        for j, peer in enumerate(peers):
            assert peer['completion_tokens']==128 and peer['fixture']==4*r['pair']+j
            assert peer['start_ns']+1e9*peer['ttft_s'] < r['start_ns'] < peer['end_ns']
            assert abs((r['start_ns']-peer['start_ns'])/1e9 - (1.25-.05*j)) < .03
        replay.append((key, r['sha256'], r['prompt_tokens'], r['text'],
                       [(q['fixture'],q['prompt_tokens'],q['ids_sha256'],q['text_sha256']) for q in peers]))
        r['selection'] = max(t['selected_s'])
        r['service'] = r['ttft_s'] - r['selection']
        r['wait_ms'] = max(t['rank_join_ms'])
        if len(peers)==4:
            r['release'] = (min(q['end_ns'] for q in peers)-r['start_ns'])/1e9
            r['tail'] = r['ttft_s'] - r['release']
    if work is None:
        work = replay
    assert replay == work, [(i, k[:4], v[:4]) for i,(k,v) in enumerate(zip(work,replay)) if k!=v]
    trials[label] = rows
    print(label, 'ready/adopted', sum(t['ready'] for t in d['prefill']), sum(t['adopted'] for t in d['prefill']),
          'free MiB', d['free_mib'], 'swap', d['prefill_deltas']['pswpout'], 'faults',sum(t['worker_majflt'] for t in d['prefill']),
          'GiB',round(d['prefill_read_bytes']/2**30,2), 'IOPS', round(median(r['reads']*1e9/(r['end_ns']-r['start_ns']) for r in rows)))
    for level in load('decode')['levels']:
        print(' C%d %.2f/%.2f %.2f' % (level['concurrency'],level['median_wall_tps'],level['median_tps'],
                                      median(r['p95_stream_gap_ms'] for r in level['runs'])))
    for n in (16384, 32768):
        for state in ('fresh','warm','evicted'):
            group = [r for r in rows if (r['active'],r['target'],r['state']) == (4,n,state)]
            print(n, state, 'TTFT / tok/s / selection / service', *(round(median(r[k] for r in group),3)
                  for k in ('ttft_s','prefill_tps','selection','service')))
    for state in ('fresh','warm','evicted'):
        group = [r for r in rows if r['active']==4 and r['state']==state]
        print(state, 'median rank wait ms / % TTFT', round(median(r['wait_ms'] for r in group),3),
              round(median(r['wait_ms']/(10*r['ttft_s']) for r in group),3))

for pair in '12':
    for active in (0,1,3,4):
        pairs = [(a,b) for a,b in zip(trials['off'+pair],trials['on'+pair]) if a['active']==active]
        def change(key, group):
            return round(median(100*(b[key]/a[key]-1) for a,b in group),2)
        print(pair,active,'TTFT %',change('ttft_s',pairs),'faster',sum(b['ttft_s']<a['ttft_s'] for a,b in pairs), '/', len(pairs))
        if active:
            for key in ('peer_wall_tps','p95_ms','max_ms'):
                print(' ', key, *(round(median(x[j][key] for x in pairs),2) for j in (0,1)), 'delta %', change(key,pairs))
        if active==4:
            for key in ('ttft_s','selection','service','release','tail'):
                print(' ', key, *(round(median(x[j][key] for x in pairs),3) for j in (0,1)),
                      'delta ms',round(median(1000*(b[key]-a[key]) for a,b in pairs),1))
            for state in ('fresh','warm','evicted'):
                group = [(a,b) for a,b in pairs if a['state']==state]
                print(' ',state,'TTFT %',change('ttft_s',group),'delta ms',
                      round(median(1000*(b['ttft_s']-a['ttft_s']) for a,b in group),1))

for n in (16384, 32768):
    for active in (1,3,4):
        group = [r for rows in trials.values() for r in rows if (r['target'],r['active']) == (n,active)]
        print(n,active,'peer gaps ms (median p95, median max, worst)',
              round(median(r['p95_ms'] for r in group),2),round(median(r['max_ms'] for r in group),2),
              round(max(r['max_ms'] for r in group),2))
