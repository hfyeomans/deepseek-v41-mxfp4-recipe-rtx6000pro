"""Cross-check both rank views, then compare post-conversion weights across launches."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(out):
    ranks = [json.loads((out/f'rank{i}.json').read_text()) for i in (0,1)]
    assert [r['rank'] for r in ranks] == [0,1]
    arenas = ranks[0]['arenas']
    assert set(arenas) == set(ranks[1]['arenas']) == set(map(str,range(40)))
    assert len(set(tuple(a[:2]) for a in arenas.values())) == 40
    for layer, (dev, ino, size, sha) in arenas.items():
        assert ranks[1]['arenas'][layer] == [dev, ino, size, None]
        assert size > 0 and len(sha) == 64
    for r in ranks:
        counts = Counter(k.split('.')[-1] for k in r['weights'] if '.mlp.experts.' in k)
        for field in ('w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv'):
            assert counts[field]==40, counts
    assert ranks[0]['tables'] == ranks[1]['tables']
    info = dict(run=out.name, registered_arenas=len(arenas),
                shared_bytes=sum(v[2] for v in arenas.values()),
                arena_digest=digest({k:v[2:] for k,v in arenas.items()}),
                parameters=[len(r['weights']) for r in ranks],
                parameter_bytes=[sum(v[2] for v in r['weights'].values()) for r in ranks],
                parameter_digest=[digest(r['weights']) for r in ranks],
                mapped_exclusions=ranks[0]['tables'])
    print(json.dumps(info, separators=(',',':')), flush=True)
    return {k:v for k,v in info.items() if k!='run'}


if __name__=='__main__':
    assert __debug__
    baseline=read(Path(sys.argv[1]))
    for path in sys.argv[2:]:
        current=read(Path(path))
        assert current==baseline, [k for k in current if current[k]!=baseline[k]]
