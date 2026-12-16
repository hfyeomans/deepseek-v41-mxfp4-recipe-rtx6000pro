"""Pair E55c submissions by prompt and load. Keep peer variability visible."""
import json
from pathlib import Path
from statistics import median


def tail(r):
    # Client proxy for when a slot opens, not a scheduler timestamp.
    return r['ttft_s'] - (min(p['end_ns'] for p in r['peers']) - r['start_ns']) / 1e9


for pair in '12':
    control, candidate = [json.loads((Path(__file__).parent / (arm+pair) / 'prefill.json').read_text())['runs']
                          for arm in 'op']
    for state in ('idle', 'queued'):
        matched = [(a, b) for a, b in zip(control, candidate, strict=True) if a['state'] == state]
        assert len(matched) == 6
        for a, b in matched:
            assert all(a[k] == b[k] for k in ('sha256', 'state', 'prompt_tokens', 'text', 'target', 'pair'))
            assert [p['fixture'] for p in a['peers']] == [p['fixture'] for p in b['peers']]
        changes = [100*(b['ttft_s']/a['ttft_s']-1) for a, b in matched]
        print(pair, state, 'faster', sum(c < 0 for c in changes), 'of 6, median TTFT change %', round(median(changes), 2))
        if state == 'queued':
            diffs = [tail(b)-tail(a) for a, b in matched]
            print('  after first peer finished: faster', sum(d < 0 for d in diffs), 'median s', round(median(diffs), 3))
            identical = [all(p['text_sha256'] == q['text_sha256'] for p, q in zip(a['peers'], b['peers']))
                         for a, b in matched]
            print('  rounds with all four peer outputs matching:', sum(identical), 'of 6')
