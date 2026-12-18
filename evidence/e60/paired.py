"""Check E60a at the scheduler and client boundaries, then compare matched arrivals."""
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def check_runs(directory, policy, reference):
    def load(name):
        return json.loads((directory / f'{name}.json').read_text())

    m = load('manifest')
    assert not m['errors'] and not m['overlay']['dirty'] and not m['recipe']['dirty']
    assert load('verify')['pass'] and m['config']['ENGRAM_ADMISSION_PREFETCH'] == '0'
    assert m['config'].pop('EXTRA_SERVER_ARGS') == f'--prefill-decode-interval {int(policy != "off")}'
    for name in ('prefill', 'decode', 'verify'):
        stamp = load(name)['evidence']
        assert stamp['manifest_hash'] == m['content_hash'] and stamp['container_check'] == 'match'
        assert stamp['container_id'] == m['container']['id']
    logs = [[], []]
    for line in (directory/'cadence.txt').read_text().splitlines():
        rank, *event = map(int, re.search(r'TP([01])\] E60 (\d+) (\d+) (\d+) (\d+) (\d+)$', line).groups())
        logs[rank].append(event)
    rows = load('prefill')['runs']
    assert len(rows) == len(reference) == 72
    for r, ref, widths in zip(rows, reference, load('rounds'), strict=True):
        assert all(r[k] == ref[k] for k in ('pair','state','active','target','sha256','prompt_tokens','text'))
        w = r['active']
        assert w == len(r['peers'])
        for p, q in zip(r['peers'], ref['peers'], strict=True):
            assert all(p[k] == q[k] for k in ('fixture','prompt_tokens','completion_tokens','ids_sha256','text_sha256'))
            assert p['start_ns'] + p['ttft_s']*1e9 < r['start_ns'] < p['end_ns']
        if w:
            duration = max(p['end_ns'] for p in r['peers']) - min(p['start_ns'] for p in r['peers'])
            assert math.isclose(r['peer_wall_tps'], w*128*1e9/duration)
        steps = math.ceil(r['prompt_tokens']/8192)
        expected = [0] * (steps-1)
        if w in (1, 3):
            if policy == 'every':
                expected = [w] * (steps-1)
            elif policy == 'mid' and steps == 4:
                expected[1] = w
        assert widths == expected
        for rank in logs:
            batch = [e for e in rank if r['start_ns'] <= e[0] <= r['end_ns']]
            assert len(batch) == steps and all(e[1] == r['prompt_tokens'] for e in batch)
            for a, b, width in zip(batch[:-1], batch[1:], expected, strict=True):
                if width:
                    assert b[2:] == [a[2]+2, a[2]+1, width]
                else:
                    assert b[2] == a[2]+1 and b[3] < a[2]
        if w and directory.name.startswith(('base', 'mid')):
            assert all(len(p['gaps']) == 127 and min(p['gaps']) > 0 for p in r['peers'])
            gaps = sorted(g for p in r['peers'] for g in p['gaps'])
            assert r['max_ms'] == gaps[-1]
            assert r['p95_ms'] == gaps[math.ceil(len(gaps)*.95)-1]
    return rows, [m[k] for k in ('config','recipe','overlay','boot_id','image')]


def compare(root, baseline, candidate, trial):
    reference = json.loads((Path(__file__).parents[1]/'e55/adaptive/off1/prefill.json').read_text())['runs']
    old, control = check_runs(root/f'{baseline}{trial}', 'off', reference)
    new, experiment = check_runs(root/f'{candidate}{trial}', 'mid' if candidate == 'mid' else 'every', reference)
    assert control == experiment
    for size in (16384, 32768):
        for active in (0, 1, 3, 4):
            samples = [(a,b) for a,b in zip(old,new) if a['target'] == size and a['active'] == active]
            assert len(samples) == 9
            fields = ['ttft_s'] + (['max_ms','p95_ms','peer_wall_tps'] if active else [])
            for key in fields:
                x, y = zip(*[(a[key], b[key]) for a,b in samples])
                delta = median(100*(b/a-1) for a,b in zip(x,y))
                print(candidate, trial, size, active, key, f'{median(x):.3f} → {median(y):.3f} ({delta:+.2f}%)')
            if candidate == 'mid' and size == 32768 and active in (1, 3):
                for label, arm in zip((baseline, candidate), zip(*samples)):
                    stalls = [[g for g in p['gaps'] if g > 1000] for r in arm for p in r['peers']]
                    counts = sorted(set(map(len, stalls)))
                    print(label, trial, size, active, 'pauses >1s per stream', counts,
                          'median total seconds', round(median(map(sum, stalls))/1000, 3))


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    for baseline, candidate in [('off','on'), ('base','mid')]:
        for trial in (1, 2):
            compare(root, baseline, candidate, trial)
