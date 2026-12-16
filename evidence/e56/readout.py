"""Recompute the E56 tables from compact task totals without the raw recorder tensors."""
import json
from pathlib import Path
import sys

import numpy as np

from record import TRAIN, UNSEEN


def ratios(totals):
    steps, routes, layers, tokens, prefill = np.moveaxis(totals, -1, 0)
    return 100 * routes / (240 * steps), layers / steps, 100 * prefill / (240 * tokens)


def main(root):
    scores = json.loads((root / 'scores.json').read_text())
    traffic = json.loads((root / 'traffic.json').read_text())['runs']
    assert list(scores) == [r['key'] for r in traffic] == [f'{f}-{i}' for f in TRAIN+UNSEEN for i in range(8)]
    fields = ('steps', 'cpu_routes', 'cpu_layers', 'prefill_tokens', 'prefill_cpu')
    maps = ('el8', 'balanced', 'blend')
    for r in traffic:
        n = r['completion_tokens'] - 1
        held = n - n//2 if r['key'].split('-')[0] in TRAIN else n
        for name in maps:
            result = scores[r['key']][name]
            assert result['steps'] == held and result['prefill_tokens'] == r['prompt_tokens']
            assert 0 <= result['cpu_layers'] <= result['cpu_routes'] <= 6*result['cpu_layers']
    print('prefill / all decode', sum(r['prompt_tokens'] for r in traffic), sum(r['completion_tokens']-1 for r in traffic))
    print('family, scored steps, decode CPU %, layers per step, prefill CPU % (el8 / balanced / blend)')
    rng = np.random.default_rng(56)
    groups = [(f, (f,)) for f in TRAIN+UNSEEN]
    groups.extend([('later', TRAIN), ('unseen', UNSEEN), ('unseen code', ('sglang', 'rust', 'go'))])
    for title, families in groups:
        tasks = np.array([[[[scores[f'{f}-{i}'][name][key] for key in fields] for name in maps]
                           for i in range(8)] for f in families])
        totals = tasks.sum(axis=(0, 1))
        print(title, totals[0, 0], *(' / '.join(f'{v:.2f}' for v in col) for col in ratios(totals)), sep=' | ')
        if len(families) > 1:
            # Paired resampling within families keeps the workload mix fixed.
            samples = sum(group[rng.integers(8, size=(10000, 8))].sum(axis=1) for group in tasks)
            cpu, layers, _ = ratios(samples)
            for j in (1, 2):
                wins = (tasks[:,:,j,1] < tasks[:,:,0,1]).sum()
                print(maps[j], 'wins', wins, 'of', 8*len(families), '95% intervals: CPU pp, layers',
                      *(np.percentile(col[:,j]-col[:,0], [2.5,97.5]).round(2) for col in (cpu, layers)))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
