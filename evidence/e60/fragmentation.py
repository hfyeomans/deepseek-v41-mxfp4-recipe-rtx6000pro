"""E60f.3: join historical host samples to measured stages. Run from the repo root."""
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo


def read(path):
    return json.loads(path.read_text())


def host(path, stage, report=None):
    manifest = read(path / 'manifest.json')
    assert not manifest['errors']
    digest = manifest['content_hash']
    if report is not None:
        assert report['evidence']['manifest_hash'] == digest
    power = path / ('busy4/power.csv' if stage == 'busy4' else stage + '.csv')
    # The original nvidia-smi sampler wrote local dates without a UTC offset.
    with power.open() as f:
        times = [datetime.strptime(r['timestamp'], '%Y/%m/%d %H:%M:%S.%f')
                 .replace(tzinfo=ZoneInfo('America/New_York')).timestamp() for r in csv.DictReader(f)]
    start, end = min(times), max(times)
    with (path / 'host-memory.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if start <= float(r['unix_s']) <= end]
    stamps = [float(r['unix_s']) for r in rows]
    assert stamps and stamps[0] - start < 1.1 and end - stamps[-1] < 1.1
    assert all(0 < b-a < 1.1 for a, b in zip(stamps, stamps[1:]))
    blocks = [int(r['normal_order9_plus_blocks']) for r in rows]
    free = [int(r['MemFree_KiB']) for r in rows]
    return dict(run=path.name, stage=stage, manifest=digest, samples=len(rows),
                blocks=median(blocks), free_gib=round(median(free)/2**20, 2),
                share_floor_pct=round(median(100*2048*b/k for b, k in zip(blocks, free)), 3),
                direct_stalls=int(rows[-1]['compact_stall']) - int(rows[0]['compact_stall']))


def stages():
    for trial in map(json.loads, Path('evidence/e60/e60f-periods.jsonl').read_text().splitlines()):
        name = trial['run']
        path = Path('results', 'e61' if name.startswith('agent-') else 'e60f', name)
        row = host(path, 'coding', read(path / 'coding/report.json'))
        assert row['manifest'] == trial['manifest'] and abs(row['samples'] - trial['wall_s']) < 3
        yield dict(row, slow_bins=sum(v > 7 for _, _, v in trial['bins']),
                   correct_h=round(3600*trial['passed']/trial['wall_s']))
        if path.parent.name == 'e60f':
            batches = read(path / 'fixed.json')
            rates = [b['results']['wall_tps'] for b in batches if b['width'] == 4 and b['limit'] == 512]
            assert len(rates) == 3
            yield dict(host(path, 'fixed'), c4=round(median(rates), 2))

    agents = [json.loads(line) for line in Path('evidence/e61/agents.jsonl').read_text().splitlines()]
    for exp, stage, offset, arms in [('e60e', 'controls', 3, ['stock1', 'low1', 'low2', 'stock2']),
                                     ('e61', 'fixed', 6, ['agent-' + r['run'] for r in agents])]:
        for name in arms:
            path = Path('results', exp, name)
            report = read(path / 'speed.json')
            assert report['fixture_offset'] == offset and report['max_tokens'] == 256
            rates = {r['concurrency']: round(r['median_wall_tps'], 2) for r in report['levels']}
            yield dict(host(path, stage, report), c2=rates[2], c4=rates[4])

    for i in range(14, 18):
        path = Path('results/e58') / f'live{i}'
        traffic = read(path / 'busy4/traffic.json')
        assert len(traffic['runs']) == 8 and all(len(r['requests']) == 4 for r in traffic['runs'])
        yield dict(host(path, 'busy4', traffic), c4=round(traffic['summary']['4']['wall'], 2))


if __name__ == '__main__':
    assert __debug__
    for row in stages():
        print(json.dumps(row, allow_nan=False, separators=(',', ':')))
