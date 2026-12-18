"""E60b: separate the first admission from the three followers. PYTHONPATH=scripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import runpy
from statistics import median
import subprocess
import time

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

URL = 'http://127.0.0.1:8000'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
TASKS = ('a stable priority queue', 'a streaming JSON reader', 'an interval tree',
         'a sliding median', 'an insertion-ordered set', 'a trie with deletion',
         'a sparse bit set', 'a scheduler with deadlines', 'a line wrapping iterator',
         'a consistent hash ring', 'a double-ended heap', 'a bounded message bus',
         'a delta encoder', 'a prefix sum index', 'a streaming deduplicator',
         'a cache with weighted eviction')
HELD_OUT = ('a ring buffer', 'a lazy CSV reader', 'a range minimum index', 'a rolling sum',
            'a multiset', 'a radix tree', 'a compact boolean array', 'a round robin queue',
            'a line number index', 'a hash table with chaining', 'a binary heap', 'a token bucket',
            'a run length encoder', 'a suffix array', 'a merge iterator', 'a cache with expiry')


def schedule():
    for i in range(16):
        yield 'short', 4, i
        if i % 2 == 0:
            yield 'short', 1, i // 2
        if i % 4 == 0:
            for width in (1, 4):
                for case in ('below', 'above'):
                    yield case, width, i // 4


def prompt(case, width, i, j, held_out=False):
    family = (i + j) % 4
    if case == 'short':
        if family == 3:
            side = 'heads' if width == 4 else 'tails'
            if held_out:
                return (f'Find the mean number of fair coin flips to see {i + 3} total {side}. '
                        'Prove it by two methods and check a small example.')
            return (f'Derive the expected number of fair coin tosses until {i + 3} consecutive '
                    f'{side}. Give two independent proofs, then check one small case numerically.')
        language = ('Python', 'Rust', 'Go')[family]
        test = 'repeated values' if width == 4 else 'invalid arguments'
        tasks = HELD_OUT if held_out else TASKS
        return (f'Implement {tasks[i]} in {language}. Explain its invariants and '
                f'time complexity. Include tests for empty inputs, {test} and boundary cases.')
    # Keep the page counts of the two three-request waves equal. Only one
    # wave should reach the streaming threshold by actual input length.
    count = {'below': {1: 910, 4: 270}, 'above': {1: 1080, 4: 370}}[case][width]
    seed = 'qualify' if held_out else 'e60b'
    rng = random.Random(f'{seed}-{case}-{width}-{i}-{j}')
    words = 'red blue green black white orange yellow brown pink gray'.split()
    return 'Count each color in this list and return the counts as JSON:\n' + ' '.join(rng.choices(words, k=count))


def check_shape(lengths, logs, logging=True, threshold=1024):
    waves = [lengths[:1]] + ([lengths[1:]] if len(lengths) == 4 else [])
    budget = [(len(w), sum((n+255)//256*256 for n in w), 0, i) for i, w in enumerate(waves)]
    batches = re.findall(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), '
                         r'#cached-token: (\d+), .*?#running-req: (\d+),', logs)
    assert [tuple(map(int, b)) for b in batches] == budget, (batches, budget)
    expected = [sum(w) for w in waves if threshold and sum(w) >= threshold]
    for rank in (0, 1):
        streamed = re.findall(rf'TP{rank}\] \[KT layerwise prefill\] (\d+) tokens x 40 layers streamed', logs)
        assert list(map(int, streamed)) == (expected if logging else []), (rank, streamed, expected)
    return expected


def request(text, thinking, i, j, start):
    time.sleep(max(0, start + (0.025 if j else 0) - time.monotonic()))
    sent = time.monotonic()
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': text}],
                    max_tokens=16, seed=6000 + 4*i + j, thinking=thinking,
                    extra={'min_tokens': 16, 'ignore_eos': True})
    assert r.completion_tokens == 16 and (r.text or r.reasoning) and r.stream_gaps_ms
    return dict(prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), prompt_tokens=r.prompt_tokens,
                output_sha256=hashlib.sha256((r.reasoning+'\0'+r.text).encode()).hexdigest(),
                sent_ms=(sent-start)*1000, ttft_ms=r.ttft_s*1000, gaps_ms=r.stream_gaps_ms)


def run_batch(container, prompts, i):
    flush(URL)
    since = f'{time.time():.9f}'
    with ThreadPoolExecutor(len(prompts)) as pool:
        start = time.monotonic() + .04
        jobs = [pool.submit(request, text, thinking, i, j, start)
                for j, (text, thinking) in enumerate(prompts)]
        rows = [job.result() for job in jobs]
    seconds = time.monotonic() - start - rows[0]['sent_ms']/1000
    logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                   stderr=subprocess.STDOUT, text=True)
    trace = [s for s in logs.splitlines() if 'Prefill batch,' in s or 'layers streamed in' in s]
    assert all(abs(row['sent_ms'] - (25 if j else 0)) < 10 for j, row in enumerate(rows))
    return rows, seconds, trace


def main(path, held_out):
    report = {'runs': [], 'held_out': held_out}
    stamp_or_exit(report, path, 'e60/short.py')
    cfg = json.loads(path.with_name('manifest.json').read_text())['config']
    assert cfg['KT_GPU_PREFILL_LOG'] == ('0' if held_out else '1')
    assert cfg['KT_GPU_PREFILL_MIN_TOKENS'] == '1024'
    container = report['evidence']['container_id']
    for case, width, i in schedule():
        prompts = [(prompt(case, width, i, j, held_out), case == 'short' and (i+j) % 4 == 3)
                   for j in range(width)]
        rows, seconds, trace = run_batch(container, prompts, i)
        lengths = [r['prompt_tokens'] for r in rows]
        report['runs'].append(dict(case=case, width=width, index=i, requests=rows, seconds=seconds, trace=trace))
        path.write_text(json.dumps(report)+'\n')
        expected = check_shape(lengths, '\n'.join(trace), logging=not held_out)
        assert bool(expected) == (case == 'above')
        if case == 'short':
            assert max(lengths) < 64
        print(case, width, i, lengths, expected, round(median(r['ttft_ms'] for r in rows), 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--held-out', action='store_true', help='Qualification prompts with layer timing disabled')
    args = parser.parse_args()
    main(args.output, args.held_out)
