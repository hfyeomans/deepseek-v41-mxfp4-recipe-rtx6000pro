"""E58l.1: pair trace windows with the two adjacent unprofiled transitions."""
import gzip
import json
from pathlib import Path
import sys

from evidence.e58.prefix import audit
from evidence.e60.dense import paired, profile, STEPS
from evidence_manifest import load


def movement(directory):
    barriers, transfers = [], []
    for path in sorted(directory.glob('*-TP-*.trace.json.gz')):
        with gzip.open(path) as f:
            events = json.load(f)['traceEvents']
        fences = sorted((e['ts'], e['ts']+e['dur']) for e in events if e['name'] == 'gloo:barrier')
        assert len(fences) == 2*STEPS
        barriers.append(fences)
        # The diagnostic hashes slots before the first fence. Only count the
        # weight and scale transfers between the two fences of each swap.
        copies = [e for e in events if e.get('cat') == 'gpu_memcpy' and e['args']['bytes'] >= 184320]
        for begin, end in zip(fences[::2], fences[1::2], strict=True):
            for direction in ('HtoD', 'DtoH'):
                selected = [e for e in copies if e['name'].startswith('Memcpy '+direction)
                            and begin[1] <= e['ts'] and e['ts']+e['dur'] <= end[0]]
                assert sum(e['args']['bytes'] for e in selected) == 9400320
                transfers.extend((e['ts'], e['ts']+e['dur']) for e in selected)
    pairs = list(zip(*barriers, strict=True))
    skew = sum(abs(a-c) for (a, b), (c, d) in pairs)
    tail = sum(max(b,d)-max(a,c) for (a,b), (c,d) in pairs)
    assert all(max(a,c) <= min(b,d) for (a,b), (c,d) in pairs)
    return dict(barrier_skew_ms=skew/STEPS/1000, barrier_tail_ms=tail/STEPS/1000,
                transfer_union_ms=profile['union_ms'](transfers)[0]/STEPS)


def main(root):
    manifest = load(root/'manifest.json')
    for kind in ('fixed', 'frozen', 'keep'):
        report = json.loads((root/f'{kind}.json').read_text())
        stamp = report['evidence']
        assert stamp['manifest_hash'] == manifest['content_hash'] and stamp['container_check'] == 'match'
        assert stamp['container_id'] == manifest['container']['id'] and report['kind'] == kind
        assert [r['profile'] for r in report['runs']] == [False, True, False]
        runs = []
        for r in report['runs']:
            if kind != 'frozen':
                audit(r)
            before, first, answer = r['before'], r['first'], r['answer']
            assert r['batches'] == [[1, 1024, 0], [3, 768, 0], [1, 256, 768]]
            runs.append(dict(solo_ms=(before['end']-before['sent'])/1e6,
                             burst_ms=(max(j['end'] for j in first)-first[0]['sent'])/1e6,
                             return_ms=answer['ttft_ms'], digests=[j['digest'] for j in [before, *first, answer]],
                             recovery_ms=[(t['done']-t['begin'])/1e6 for t in r['ranks']]))
        record = dict(manifest=manifest['content_hash'], kind=kind, runs=runs,
                      solo=paired(root/kind/'c1'), burst=paired(root/kind/'c4', multiplies_per_step=210))
        if kind == 'keep':
            record['move'] = movement(root/kind/'c4')
        print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
