"""E57 fixed-length coding and mixed-load comparison. Run from the root with PYTHONPATH=scripts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import runpy
from statistics import median
import sys
import time

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

URL = 'http://127.0.0.1:8000'
MODEL = 'dsv41-flash-hybrid'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
decode = runpy.run_path('scripts/bench-decode.py')
make_prompt = runpy.run_path('scripts/bench-prefill.py')['make_prompt']


def prompts():
    cases = []
    for pair, rust, go in (
        (('verify', 'stress-kv-full'), 'a streaming histogram with mergeable buckets',
         'a bounded pool that preserves the order of results'),
        (('verify-batch-consistency', 'verify-disconnect-abort'), 'a stable priority queue with cancellation',
         'an incremental reader that handles split UTF-8 characters'),
        (('evidence_manifest', 'bench-reasoning'), 'a sparse time series supporting range queries',
         'a streaming join of two sorted event feeds with duplicate timestamps'),
    ):
        for name in pair:
            code = Path(f'scripts/{name}.py').read_text()[:3400]
            cases.append(f'Write a maintenance review of {name}.py. Trace one input through the code, '
                         'then propose a small refactor and give concrete pytest cases for its edge cases.\n' + code)
        for language, task in [('Rust', rust), ('Go', go)]:
            cases.append(f'In {language}, implement {task}. Explain the API, invariants, memory cost and '
                         'failure behavior. Show executable examples and tests, including empty input.')
    return cases


def groups(c):
    return [list(range(i, i+c)) for i in range(0, 12, c)]


def coding(path, cases):
    decode['FIXTURE_SETS']['e57'] = cases
    report = {'prompts': [hashlib.sha256(p.encode()).hexdigest() for p in cases], 'runs': []}
    for c in (1, 2, 4):
        decode['one_run'](URL, MODEL, c, 64, 5700, True)
        runs = []
        for ids in groups(c):
            flush(URL)
            r = decode['one_run'](URL, MODEL, c, 384, 5710+ids[0], True, ids[0], 'e57')
            assert r['completion_tokens'] == [384]*c and r['stream_gap_count'] > 0
            assert all(t > 0 for t in r['per_seq_tps'])
            runs.append(dict(ids=ids, **r))
        report['runs'].extend(runs)
        print('C', c, 'wall, aggregate, p95 ms:', *(round(median(r[k] for r in runs), 2)
              for k in ('wall_tps', 'aggregate_decode_tps', 'p95_stream_gap_ms')), flush=True)
    stamp_or_exit(report, path, 'e57/traffic.py')
    path.write_text(json.dumps(report, indent=1)+'\n')


def mixed(path, cases):
    rows = []
    with ThreadPoolExecutor(1) as pool:
        for i in range(3):
            for n in (16384, 32768):
                prompt = make_prompt(n, random.Random(5720+n+i))
                flush(URL)
                start = time.monotonic()
                # The longer review prompts can still be prefilling at 1.25 s.
                job = pool.submit(chat_stream, URL, MODEL, [{'role': 'user', 'content': cases[4*i+2]}],
                                  max_tokens=192, extra={'min_tokens': 192, 'ignore_eos': True})
                time.sleep(1.25)
                delay = time.monotonic() - start
                r = chat_stream(URL, MODEL, [{'role': 'user', 'content': prompt}], max_tokens=1)
                peer = job.result()
                assert peer.ttft_s < delay < peer.total_s and peer.completion_tokens == 192, (
                    peer.ttft_s, delay, peer.total_s, peer.completion_tokens)
                assert r.prompt_tokens > 8192 and r.completion_tokens == 1 and r.text
                gaps = sorted(peer.stream_gaps_ms)
                rows.append(dict(pair=i, target=n, delay_s=delay, prompt_tokens=r.prompt_tokens,
                                 ttft_s=r.ttft_s, prefill_tps=r.prompt_tokens/r.ttft_s,
                                 peer_ttft_s=peer.ttft_s, peer_wall_tps=192/peer.total_s,
                                 p95_ms=gaps[math.ceil(.95*len(gaps))-1], max_ms=gaps[-1]))
                print('mixed', n, i, 'TTFT', round(r.ttft_s, 3), 'longest gap ms', round(gaps[-1]), flush=True)
    report = stamp_or_exit({'runs': rows}, path, 'e57/traffic.py')
    path.write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    tasks = prompts()
    coding(root/'coding.json', tasks)
    mixed(root/'mixed.json', tasks)
