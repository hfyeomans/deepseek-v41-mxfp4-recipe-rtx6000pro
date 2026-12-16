import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

root = Path('results/e55')
first = None
seed = None
for label in sys.argv[1:]:
    p = root / label
    def load(file):
        return json.loads((p / (file + '.json')).read_text())
    mf = load('manifest')
    print(label, mf['overlay']['short'], 'initial MiB', [r['resident_bytes']//2**20 for r in mf['box']['engram_residency']])
    assert not mf['errors'] and not (p/'kernel.log').stat().st_size
    prefill = load('prefill')
    runs = prefill['runs']
    adaptive = 'active' in runs[0]
    eviction_trial = 'prior' in runs[0] or adaptive
    storage = prefill.get('storage')
    cache_trial = 'prior_to_drop' in prefill or (eviction_trial and not storage)
    admission_trial = 'peers' in runs[0]
    assert len(runs) == (72 if adaptive else 12 if admission_trial else 24 if cache_trial or storage else 18)
    if admission_trial:
        admissions, adopted, selected = [], [], []
        enabled = int(mf['config']['ENGRAM_ADMISSION_PREFETCH'])
        for line in (p/'admission.txt').read_text().splitlines():
            rank, tag, record = re.search(r'TP(\d)\] E55[cg] (admission|adopted|selected) (.*)$', line).groups()
            if tag=='admission':
                admissions.append((rank, *map(int,record.split())))
            elif tag=='selected':
                selected.append((rank, *map(int,record.split())))
            else:
                ns, shard, n, ready = record.split()
                adopted.append((rank, int(ns), shard[9:11], int(n), int(ready)))
    key = [(r['sha256'], r['prompt_tokens'],r['text']) for r in runs]
    if first is None:
        first = key
    assert first == key, [(i, a, b) for i,(a,b) in enumerate(zip(first,key)) if a!=b]
    if eviction_trial:
        if adaptive:
            for i in range(0, len(runs), 3):
                assert [r['state'] for r in runs[i:i+3]] == ['fresh', 'warm', 'evicted']
                assert key[i+1][:2] == key[i+2][:2]
        else:
            for i in range(0, len(runs), 4):
                assert key[i:i+2] == key[i+2:i+4]
                assert runs[i]['state'] == runs[i+2]['state'] == 'fresh'
                assert {runs[i+1]['state'],runs[i+3]['state']} == {'warm','evicted'}
        for r in runs:
            assert len(r['before']) == 2 and all((s['resident_bytes'] > 0) == (r['state']=='warm' and storage != 'direct') for s in r['before'])
            assert all(s['shard'].endswith('.packed') == (storage == 'packed') for s in r['before'])
        events = re.findall(r'TP([01])\] E55e (reset|evict) model-000(4[78])-of-00048.safetensors', (p/'server.log').read_text())
        modes = ['reset' if r['state']=='fresh' else 'evict' for r in runs if r['state']!='warm']
        for rank in '01':
            for shard in ('47','48'):
                assert [mode for j,mode,s in events if j==rank and s==shard] == modes
    rows = []
    for line in (p/'worker.txt').read_text().splitlines():
        m = re.search(r'TP(\d)\] E54 (\d+) model-000(4[78])-of-00048.safetensors (\d+) (faults|join_us) (\d+)(?: hits (\d+))?$',line)
        assert m,line
        rank,ns,shard,n,tag,value,hits = m.groups()
        assert (hits is not None) == (cache_trial and tag=='faults')
        rows.append((int(ns),rank,shard,int(n),tag,int(value),int(hits or 0)))
    groups = defaultdict(list)
    measurements = []
    fresh = []
    for i,r in enumerate(runs):
        chunk = [x for x in rows if r['start_ns'] <= x[0] <= r['end_ns']]
        joins = [x for x in chunk if x[4]=='join_us']
        if r['state']=='fresh' or (admission_trial and not adaptive):
            fresh.extend(x[5]/1000 for x in joins)
        for rank in '01':
            for shard in ('47','48'):
                count = sum(x[3] for x in joins if x[1:3]==(rank,shard))
                assert 0 <= r['prompt_tokens']*24-count <= 256,(i,rank,shard,count,r['prompt_tokens']*24)
        faults = sum(x[5] for x in chunk if x[4]=='faults')
        waits = [sum(x[5] for x in joins if x[1]==rank)/1000 for rank in '01']
        rec = dict(pair=r['pair'],target=r['target'],source=r['source'],state=r['state'],worker_majflt=faults,
                   joins=len(joins),fetches=len(chunk)-len(joins),rank_join_ms=waits,max_join_ms=max(x[5] for x in joins)/1000)
        if admission_trial:
            arr = sorted(x for x in admissions if r['start_ns'] <= x[1] <= r['end_ns'])
            used = sorted(x for x in adopted if r['start_ns'] <= x[1] <= r['end_ns'])
            assert [x[0] for x in arr] == ['0','1'] and all(x[2]==r['prompt_tokens'] and x[3]==len(r['peers']) for x in arr), arr
            expect = enabled
            if adaptive:
                assert len(r['peers']) == r['active']
                expect = enabled and r['active'] == 4
                starts = [x for x in selected if r['start_ns'] <= x[1] <= r['end_ns']]
                assert {x[0] for x in starts} == {'0','1'} and all(x[2]==r['prompt_tokens'] for x in starts)
                rec['selected_s'] = [(min(x[1] for x in starts if x[0]==j)-r['start_ns'])/1e9 for j in '01']
            else:
                assert len(r['peers'])==(4 if r['state']=='queued' else 0)
            assert sorted((x[0],x[2],x[3]) for x in used) == [(j,s,8192*24) for j in '01' for s in ('47','48')]*expect,used
            rec.update(active=len(r['peers']), fill_lengths=[x[4] for x in arr],
                       admission_ms=[x[5]/1e6 for x in arr], adopted=len(used), ready=sum(x[4] for x in used),
                       first_join_s=(min(x[0] for x in joins)-r['start_ns'])/1e9)
        if cache_trial:
            rec['lookup_rows'] = sum(x[3] for x in chunk if x[4]=='faults')
            rec['hit_rows'] = sum(x[6] for x in chunk)
            assert 0 <= rec['hit_rows'] <= rec['lookup_rows'] and rec['lookup_rows'] > 0
        measurements.append(rec)
        groups[r['source'],r['state'],r['target']].append([r['ttft_s'],r['prefill_tps'],faults,*waits,r['read_bytes']/2**30,r['reads']*1e9/(r['end_ns']-r['start_ns'])])
    for k,v in groups.items():
        print(*k, *(round(st.median(col),3) for col in zip(*v)))
        if admission_trial:
            g = [r for r in measurements if (r['source'],r['state'],r['target'])==k]
            print('  ready',sum(r['ready'] for r in g),'of',sum(r['adopted'] for r in g),
                  'median first join s',round(st.median(r['first_join_s'] for r in g),3))
    if admission_trial:
        for name in ('peer_wall_tps','p95_ms','max_ms'):
            v = [r[name] for r in runs if r['peers']]
            print(name, 'median/max', round(st.median(v),2), round(max(v),2))
    levels = load('decode')['levels']
    for c in levels:
        assert len(c['runs'])==3 and all(r['completion_tokens']==[256]*c['concurrency'] for r in c['runs'])
        print('C'+str(c['concurrency']), round(c['median_wall_tps'],2),round(c['median_tps'],2), round(st.median(r['p95_stream_gap_ms'] for r in c['runs']),2))
    vram = list(csv.reader((p/'vram.csv').read_text().splitlines()))
    power = load('thermal-summary')['thermal.csv']
    mem = list(csv.DictReader((p/'host-memory.csv').read_text().splitlines()))
    start, ready = [float((p/(name+'.time')).read_text()) for name in ('start','ready')]
    rd0,rd1 = [int((p/(name+'.stat')).read_text().split()[2]) for name in ('start','ready')]
    live = [r for r in mem if runs[0]['start_ns']/1e9 <= float(r['unix_s']) <= runs[-1]['end_ns']/1e9]
    assert live and all(int(r['oom_kill'])==int(mem[0]['oom_kill']) for r in mem)
    extra = {'free_mib':[min(int(v) for gpu,v in vram if gpu==g) for g in '01'],
             'ready_and_primed_s':round(ready-start,3), 'startup_read_bytes':(rd1-rd0)*512,
             'fresh_join_count':len(fresh),'fresh_join_p99_ms':st.quantiles(fresh,n=100,method='inclusive')[98],
             'prefill_read_bytes':sum(r['read_bytes'] for r in runs),
             'prefill_min_locked_kib':min(int(r['Mlocked_KiB']) for r in live),
             'prefill_deltas':{k:int(live[-1][k])-int(live[0][k]) for k in ('pswpin','pswpout','psi_full_us')},
             'host_counter_deltas':{k:int(mem[-1][k])-int(mem[0][k]) for k in ('pswpin','pswpout','oom_kill')},
             'prefill':measurements}
    if (p/'pages.jsonl').exists():
        phases = [json.loads(line) for line in (p/'pages.jsonl').read_text().splitlines()]
        assert [x['phase'] for x in phases] == ['seed','ready','prime','end']
        initial = phases[0]['shards']
        if seed is None:
            seed = initial
        assert initial == seed and len(seed)==2
        for shard, observed in zip(seed,mf['box']['engram_residency'],strict=True):
            assert observed['shard']==shard['shard'] and observed['resident_bytes']==shard['target']*4096
            assert shard['target']==shard['matched']==shard['resident']>0
        for phase in phases:
            for a,b in zip(seed,phase['shards'],strict=True):
                assert all(a[k]==b[k] for k in ('shard','sha256','target'))
                assert 0<=b['matched']<=min(b['resident'],b['target'])
        extra['residency'] = phases
        extra['ready_before_prime_s'] = round(float((p/'seen.time').read_text())-start,3)
        extra['non_engram_gib_at_cleanup'] = float(re.search(r'\(([\d.]+) GiB was resident\)',(p/'wait.txt').read_text())[1])
        advised = re.findall(r'TP([01])\] E55d advised model-(\d+)-of-00048.safetensors',(p/'server.log').read_text())
        assert sorted(advised)==([(rank,f'{i:05d}') for rank in '01' for i in range(1,47)] if label.startswith('d') else [])
        extra['advice_calls'] = len(advised)
        print('ready',extra['ready_before_prime_s'], 'non-Engram GiB',extra['non_engram_gib_at_cleanup'],
              'retained %',*[round(100*sum(x['matched'] for x in phase['shards'])/sum(x['target'] for x in seed),3) for phase in phases])
    if cache_trial or admission_trial or storage or 'residency' in extra:
        extra['arenas'] = [json.loads(line) for line in (p/'arenas.jsonl').read_text().splitlines()]
        assert len(extra['arenas'])==2 and all(a['resident']==a['pages']>0 for a in extra['arenas'])
    if eviction_trial:
        extra['release_events'] = len(events)
        extra['join_p99_ms'] = {}
        for state in ('fresh', 'warm', 'evicted'):
            values = [x[5]/1000 for r in runs if r['state']==state for x in rows
                      if r['start_ns'] <= x[0] <= r['end_ns'] and x[4]=='join_us']
            extra['join_p99_ms'][state] = st.quantiles(values,n=100,method='inclusive')[98]
        print('p99 by state', extra['join_p99_ms'])
    if cache_trial:
        extra['capacity_rows'] = list(map(int,re.findall(r'capacity=(\d+)',(p/'capacity.txt').read_text())))
        assert len(extra['capacity_rows'])==4
        assert 0 <= int(mf['config']['ENGRAM_ROW_CACHE_MB'])*2**20 - sum(extra['capacity_rows'])*272 < 4*272
        assert bool(sum(x['hit_rows'] for x in measurements)) == bool(sum(extra['capacity_rows']))
        if not eviction_trial:
            print('drop GiB',*[round(sum(s['resident_bytes'] for s in state)/2**30,3) for state in (prefill['prior_to_drop'],runs[18]['before'])])
        for k in groups:
            g = [x for x in measurements if (x['source'],x['state'],x['target'])==k]
            print(*k,'hit %',round(100*sum(x['hit_rows'] for x in g)/sum(x['lookup_rows'] for x in g),2))
    print(extra['free_mib'], extra['host_counter_deltas'],[(v['temp_max_c'],v['power_max_w'],v['thermal_slowdown_samples']) for v in power.values()])
    print('primed',extra['ready_and_primed_s'],'read GiB startup/prefill', round(extra['startup_read_bytes']/2**30,2), round(extra['prefill_read_bytes']/2**30,2),'p99',extra['fresh_join_p99_ms'],extra['prefill_deltas'])
    (p/'diagnostics.json').write_text(json.dumps(extra,indent=1)+'\n')
