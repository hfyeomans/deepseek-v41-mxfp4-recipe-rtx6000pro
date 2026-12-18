"""E58j: replay recovery deadlines from two E58i arrivals. No GPU required."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.arrival import check, order
from evidence.e58.deadline import screen
from evidence.e58.swaps import load
from evidence.e58.width import aligned


def curve(control, workers):
    # Ranks share a monotonic clock. The two requests do not share an origin.
    first = min(r['start'] for r in control)
    start = min(r['start'] for r in workers)
    need = np.min([[r['start'] - first + t for _, t, _ in r['read']] for r in control], axis=0)
    ready = np.max([[r['start'] - start + t for _, t in r['copies']] for r in workers], axis=0)
    assert workers[0]['pairs'] == workers[1]['pairs']
    return dict(need=need.tolist(), ready=ready.tolist(), pairs=workers[0]['pairs'])


def allowance(c, slack):
    # Credit only complete layers. We have no timestamp for a partial layer.
    completed = np.searchsorted(c['ready'], np.array(c['need']) + slack, side='right')
    return np.cumsum([0] + c['pairs'])[completed]


def stall(c, pairs):
    if sum(pairs) > sum(c['pairs']):
        return None  # Beyond measured service. Do not extrapolate.
    times = np.repeat(c['ready'], c['pairs'])
    done = np.r_[0, times][np.cumsum(pairs)]
    return int(max(0, (done - c['need']).max()))


def measurements(path, reverse, answers):
    report = json.loads(path.read_text())
    manifest = json.loads(path.with_name('manifest.json').read_text())
    stamp = report['evidence']
    assert stamp['container_check'] == 'match' and stamp['container_id'] == manifest['container']['id']
    assert not manifest['errors'] and stamp['manifest_hash'] == manifest['content_hash']
    source = path.parent.parent / report['source']
    layout = json.loads((source/'layout.json').read_text())
    assert report['layout'] == layout['map_sha256'] and 0 < layout['pairs'] <= 768
    with np.load(source/'placement0.npz') as state:
        assert hashlib.sha256(state['pairs'].tobytes()).hexdigest() == layout['history_sha256']
        pairs = np.bincount(state['pairs'][:, 0], minlength=40).tolist()
    assert sum(pairs) == layout['pairs'] and len(report['runs']) == 16
    for i, case in enumerate(('short', 'streamed')):
        for j in range(2):
            start = 8*i + 4*j
            batch = report['runs'][start:start+4]
            assert [r['kind'] for r in batch] == order(reverse)[4*j:4*j+4]
            ranks, ttft = {}, {}
            for run in batch:
                kind, client = run['kind'], run['client']
                tokens = client['prompt_tokens']
                assert run['case'] == case and (tokens == 36 if case == 'short' else 1024 <= tokens < 8192)
                key = tokens, client['digest']
                assert answers.setdefault(case, key) == key
                check(run['ranks'], kind, tokens, layout['touched'], pairs)
                ranks[kind] = run['ranks']
                ttft[kind] = round(client['ttft'] * 1e9)
            yield dict(launch=path.parent.name, case=case, repeat=j, ttft_ns=ttft,
                       manifest=stamp['manifest_hash'], layout=report['layout'],
                       slack_ns=min(10_000_000, ttft['control']//20), **curve(ranks['control'], ranks['overlap']))


def main(root, first, second):
    answers = {}
    curves = [c for i, path in enumerate((first, second)) for c in measurements(path, bool(i), answers)]
    assert curves[0]['manifest'] != curves[4]['manifest']
    # Select only on the first launch's short requests. Do not adapt the
    # selection to the reverse launch, the long prompt or the route results.
    limits = np.minimum.reduce([allowance(c, c['slack_ns']) for c in curves[:2]])
    print(json.dumps(dict(curves=curves, limits=limits.tolist())))
    tasks, prior, maps, _ = load(root)
    rng = np.random.default_rng(58)
    for trial in range(17):
        order_ids = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order_ids)
        assert ids.shape == (3584, 40, 24)
        for bounded in (False, True):
            schedule = limits if bounded else np.full(40, limits[-1])
            stats = screen(ids, maps['el8'], prior, schedule)
            waits = [stall(c, stats['pairs']) for c in curves]
            assert not bounded or all(w <= c['slack_ns'] for w, c in zip(waits[:2], curves[:2]))
            print(json.dumps(dict(trial=trial, bounded=bounded, wait_ns=waits, **stats)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
