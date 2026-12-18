"""E58l.1: split the two readers' shared wait on the audited live20/21 clock."""
import json
from pathlib import Path
import sys

from evidence.e58.arrival import check, order


def partition(ranks, ready):
    # One serial worker per rank. Give both workers a free start at admission,
    # remove all gaps between jobs and let the entire prompt overlap the work.
    service = [sum(end - start for start, end in r['copies']) for r in ranks]
    origin = min(r['start'] for r in ranks)
    previous = origin
    layers = []
    for i in range(40):
        reads = sorted(r['start'] + r['read'][i][1] for r in ranks)
        done = sorted(r['start'] + r['copies'][i][1] for r in ranks)
        exits = sorted(r['start'] + sum(r['read'][i][1:]) for r in ranks)
        assert previous <= reads[0] and max(reads[1], done[1]) <= exits[0]
        assert done[1] - origin == ready[i]
        previous = exits[1]
        # The first reader can be waiting while the other rank still computes.
        # Once both have arrived, partition by outstanding worker completions.
        layers.append(dict(entry_skew=reads[1] - reads[0],
                           neither_done=max(0, done[0] - reads[1]),
                           one_done=max(0, done[1] - max(reads[1], done[0])),
                           both_done=exits[0] - max(reads[1], done[1]),
                           exit_skew=exits[1] - exits[0]))
        assert sum(layers[-1].values()) == exits[1] - reads[0]
    assert max(service) <= ready[-1]
    return service, {k: sum(layer[k] for layer in layers) for k in layers[0]}


def main(root):
    with Path(__file__).with_name('calibrated.jsonl').open() as f:
        curves = json.loads(next(f))['curves']
    assert len(curves) == 8
    for c in curves:
        directory = root / c['launch']
        report = json.loads((directory / 'arrival.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        layout = json.loads((root / report['source'] / 'layout.json').read_text())
        stamp = report['evidence']
        assert stamp['manifest_hash'] == c['manifest'] == manifest['content_hash']
        assert stamp['container_id'] == manifest['container']['id'] and stamp['container_check'] == 'match'
        assert report['layout'] == layout['map_sha256'] == c['layout']
        start = (8 if c['case'] == 'streamed' else 0) + 4*c['repeat']
        runs = report['runs'][start:start+4]
        assert [r['kind'] for r in runs] == order(c['launch'] == 'live21')[start%8:start%8+4]
        assert all(r['case'] == c['case'] for r in runs)
        assert len({(r['client']['prompt_tokens'], r['client']['digest']) for r in runs}) == 1
        assert {r['kind']: round(r['client']['ttft'] * 1e9) for r in runs} == c['ttft_ns']
        run, = [r for r in runs if r['kind'] == 'overlap']
        ranks = sorted(run['ranks'], key=lambda r: r['rank'])
        check(ranks, 'overlap', run['client']['prompt_tokens'], layout['touched'], c['pairs'])
        service, waits = partition(ranks, c['ready'])
        control = c['ttft_ns']['control']
        target = control + (c['slack_ns'] if c['case'] == 'short' else control // 20)
        print(json.dumps(dict(launch=c['launch'], case=c['case'], repeat=c['repeat'],
                              manifest=c['manifest'], target_ns=target, service_ns=service,
                              over_target_ns=max(service)-target, reader_ns=waits)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
