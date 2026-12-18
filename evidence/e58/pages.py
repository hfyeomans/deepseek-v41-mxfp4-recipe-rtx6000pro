"""E58l.4: protect the first queued prefill and charge all work to its user."""
import json
from pathlib import Path
import sys

from evidence.e58.prefix import audit, collect
from evidence_manifest import load, stamp_or_exit


def trials():
    order = ['fixed', 'clear', 'keep', 'home']
    return [(case, 250, kinds) for kinds in (order, order[::-1]) for case in ('fork', 'queue')]


def summarize(path):
    report = json.loads(path.read_text())
    manifest = load(path.with_name('manifest.json'))
    stamp = report['evidence']
    assert stamp['container_check'] == 'match' and stamp['container_id'] == manifest['container']['id']
    assert stamp['manifest_hash'] == manifest['content_hash']
    runs = report['runs']
    assert len(runs) == 16
    for j, (case, gap, kinds) in enumerate(trials()):
        group = runs[4*j:4*j+4]
        assert len({r['ranks'][0]['plan'] for r in group}) == 1
        fixed, = [r for r in group if r['kind'] == 'fixed']
        for kind, run in zip(kinds, group, strict=True):
            assert (case, gap, kind) == (run['case'], run['gap'], run['kind'])
            audit(run)
            fifth, repeat = run['first'][4], run['answer']
            burst = run['first'][:4]
            ranks = run['ranks']
            assert fifth['tokens'] == repeat['tokens']
            changed = sum(a['digest'] != b['digest'] for a, b in zip(burst, fixed['first'][:4], strict=True))
            print(json.dumps(dict(manifest=manifest['content_hash'], reverse=j >= 2, case=case, kind=kind,
                                  batches=run['batches'], moves=ranks[0]['moves'], trigger=ranks[0]['trigger'],
                                  burst_changed=changed, until_drain_ms=(max(t['end'] for t in burst)-fifth['sent'])/1e6,
                                  plan=ranks[0]['plan'], fifth_ms=fifth['ttft_ms'], repeat_ms=repeat['ttft_ms'],
                                  fifth=fifth['digest'], repeat=repeat['digest'],
                                  elapsed_ms=(repeat['end']-run['first'][0]['sent'])/1e6,
                                  repair_ms=(max(t['done'] for t in ranks)-min(t['begin'] for t in ranks))/1e6)))


if __name__ == '__main__':
    path = Path(sys.argv[1])
    if not path.exists():
        report = dict(runs=[])
        stamp_or_exit(report, path, 'e58/pages.py')
        collect(path, report, trials())
    summarize(path)
