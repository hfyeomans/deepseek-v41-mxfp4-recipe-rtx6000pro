"""Check mappings after each layer and partition rank-0 host time, without summing peers."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys


def pressure(path, start, end):
    with (path/'host-memory.csv').open() as f:
        rows=list(csv.DictReader(f))
    def at(t):
        row=min(rows,key=lambda r:abs(float(r['unix_s'])-t))
        assert abs(float(row['unix_s'])-t)<1.1
        return row
    stamps=[at(t) for t in (float((path/'launch.start').read_text()), start, end,
            json.loads((path/'ready-times.jsonl').read_text().splitlines()[-1])['t'])]
    return {name:[int(b[k])-int(a[k]) for a,b in zip(stamps,stamps[1:])]
            for name,k in [('psi_full_us','psi_full_us'),('swap_out_pages','pswpout'),('direct_stalls','compact_stall')]}


def summarize(path):
    mapped={}
    ranks=[{}, {}]
    for line in (path/'server.log').read_text().splitlines():
        match=re.search(r'TP([01])\] E72(layer|mapped) (\d+) (.+)',line)
        if not match: continue
        rank, tag, layer, data = match.groups()
        layer=int(layer)
        if tag=='mapped':
            assert rank=='0' and layer not in mapped
            mapped[layer]=[Path(f.decode()).name for f in ast.literal_eval(data)]
        else:
            r=ranks[int(rank)]
            assert layer not in r
            r[layer]=list(map(float,data.split()))
    assert all(list(row)==list(range(40)) for row in [mapped, *ranks])
    model=json.loads((path/'manifest.json').read_text())['config']
    folder=Path(model['HF_MODEL_DIR']).expanduser()/'snapshots'/model['SNAPSHOT']
    files=sorted(folder.glob('*.safetensors'))
    assert len(files)==48
    ids={p.resolve().name:i for i,p in enumerate(files,1)}
    nums=Counter(tuple(sorted(ids[f] for f in row)) for row in mapped.values())
    assert nums=={(47,48):40}, nums
    fields=['gpu_to_sync','cpu','inspect','attach','between']
    spans=[]
    wait=[]
    for layer in range(40):
        t,g,s,c,a,b,n=ranks[0][layer]
        t1,g1,s1,c1,a1,b1,n1=ranks[1][layer]
        assert t<=g<=s<=c<=a<=b and t1<=g1<=a1<=b1
        assert n==len(mapped[layer]) and n1==-1 and s1==c1==0
        next_t=ranks[0][layer+1][0] if layer<39 else b
        assert next_t>=b
        spans.append([s-t,c-s,a-c,b-a,next_t-b])
        wait.append(max(0,min(c,b1)-max(s,a1)))
    totals=[sum(v) for v in zip(*spans)]
    elapsed=ranks[0][39][5]-ranks[0][0][0]
    assert abs(sum(totals)-elapsed)<1e-6
    return dict(run=path.name,mapped=[(k,v) for k,v in nums.items()],
                pressure=pressure(path,ranks[0][0][0],ranks[0][39][5]),
                rank0_s=dict(zip(fields,map(lambda v:round(v,4),totals))),
                rank0_epoch_s=round(elapsed,4),peer_attach_during_cpu_s=round(sum(wait),4))


if __name__=='__main__':
    assert __debug__
    for p in sys.argv[1:]:
        print(json.dumps(summarize(Path(p)),separators=(',',':')))
