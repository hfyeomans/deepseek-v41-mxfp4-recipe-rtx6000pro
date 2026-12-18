"""Compare a placement forecast on unchanged routes with measured TP2 CPU waits."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from evidence.e58.wait_cost import measure, predict
from evidence.e59.handoffs import samples


def read(path):
    return json.loads(path.read_text())


def blocks(root, manifest):
    # Select by the client's monotonic intervals, not by dump file number.
    # Greedy checks also exercise the four-stream graph outside these blocks.
    records = {}
    for rank in (0, 1):
        lines = (root/'raw'/f'timeline-rank{rank}.jsonl').read_text().splitlines()
        records[rank] = [r for r in map(json.loads, lines) if r['key'] == 'decode:4:candidate_all']
    observed = {step['n']: (step, layers) for step, layers in samples(root, 4)}
    seen = set()
    for name in ('original14', 'frozen14', 'frozen17', 'original17'):
        data = read(root/f'{name}.json')
        stamp = data['evidence']
        assert stamp['manifest_hash'] == manifest['content_hash']
        assert stamp['container_check'] == 'match' and stamp['container_id'] == manifest['container']['id']
        start = 4 if name.endswith('14') else 8
        assert [r['index'] for r in data['runs']] == list(range(start, start+4))
        batch = []
        for run in data['runs']:
            requests = run['requests']
            lo = min(r['sent'] for r in requests)
            hi = max(r['end'] for r in requests)
            numbers = []
            for rows in records.values():
                ticks = [r['n'] for r in rows if r['t'] == 'tick' and lo <= r['t0_ns'] <= hi]
                assert len(ticks) == 256 and ticks == list(range(ticks[0], ticks[0]+256))
                numbers.append([r['n'] for r in rows if r['t'] == 'step' and r['n'] in ticks])
            assert len(numbers[0]) == 8 and numbers[0] == numbers[1]
            assert numbers[0] == [n for n in ticks if n % 32 == 0]
            assert seen.isdisjoint(numbers[0])
            seen.update(numbers[0])
            batch.append((requests, [observed[n] for n in numbers[0]]))
        yield name, batch
    assert seen == set(observed)


def main(training, root):
    train = np.asarray([measure(*row) for row in samples(training, 4)])
    assert len(train) == 56
    manifest = read(root/'manifest.json')
    capture = dict(blocks(root, manifest))
    for label in ('14', '17'):
        source = root.parent/f'live{label}'
        layout = read(source/'layout.json')
        with np.load(source/'placement0.npz') as saved:
            assert hashlib.sha256(saved['slots'].tobytes()).hexdigest() == layout['map_sha256']
            slots = torch.from_numpy(saved['slots'])
        for fixed, frozen in zip(capture[f'original{label}'], capture[f'frozen{label}'], strict=True):
            a, b = fixed[0], frozen[0]
            assert len(a) == len(b) == 4 and [r['prompt'] for r in a] == [r['prompt'] for r in b]
            record = dict(launch=root.name, manifest=manifest['content_hash'], source=source.name,
                          map=layout['map_sha256'], leader=a[0]['prompt'],
                          changed=sum(x['digest'] != y['digest'] for x, y in zip(a, b)))
            for name, sample, remap in [('original', fixed[1], None), ('projected', fixed[1], slots),
                                        ('frozen', frozen[1], None)]:
                test = np.asarray([measure(step, layers, remap) for step, layers in sample])
                row = dict(routes=int(test[:, :, 0].sum()), immediate=int(test[:, :, 1].sum()),
                           inherited=int(test[:, :, 2].sum()))
                if remap is None:
                    row['steps'] = [step['n'] for step, _ in sample]
                    row['span_us'] = [step['gpu_span_ms']*1000 for step, _ in sample]
                    row['wait_us'] = test[:, :, -1].sum(axis=1).tolist()
                for model, columns in [('current', [0]), ('due', [1, 2])]:
                    _, forecast = predict(train, test, columns)
                    row[model+'_us'] = float(forecast.sum(axis=1).mean())
                record[name] = row
            print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
