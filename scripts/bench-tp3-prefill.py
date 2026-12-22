#!/usr/bin/env python3
"""E64: measure prompt processing and interruptions on a fresh, idle, draft-free TP3 server."""
import argparse
import hashlib
import json
import random
import runpy
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from openai_client import auth_headers, chat_stream

MODEL = 'dsv41-flash-hybrid'
TEMPLATE = {'enable_thinking': False}


def job(text, tokens=1, seed=0, delay=0):
    return dict(text=text, tokens=tokens, seed=seed, delay=delay)


def peer_cases():
    make = runpy.run_path(str(SCRIPTS / 'bench-prefill.py'))['make_prompt']
    fixtures = runpy.run_path(str(SCRIPTS / 'bench-decode.py'))['DISTINCT_FIXTURES']

    def fresh(n, seed):
        return make(n, random.Random(seed))

    def streamed(n, seed, lane):
        text = fresh(n, seed).split('\n\n')[0]
        return job(text + '\n\nNow list each integer from 100 to 399 inclusive, separated by commas.', 128, 4242 + lane)

    sizes = (16384, 32768, 65536, 131072)
    for n in sizes:
        yield 'first', n, 0, [job(fresh(n, 6809 + 1000*n))]
    for n in sizes:
        for rep in range(3):
            yield 'solo', n, rep, [job(fresh(n, 777 + 1000*n + rep))]
    for rep in range(3):
        start = 6940 + 100*rep
        yield 'four', 16384, rep, [job(fresh(16384, start+i), 1, 4242+i) for i in range(4)]
        yield 'stream', 16384, rep, [streamed(16384, start+i, i) for i in range(4)]
    for rep in range(3):
        clients = [job(fixtures[(6+i+rep) % len(fixtures)], 384, 4242+i) for i in range(3)]
        other = streamed(65536, 646410+rep, 3)
        waves = [('absent', 0, rep, clients), ('join', 65536, rep, clients + [other | {'delay': 1}]),
                 ('late', 65536, rep, [r | {'delay': .45} for r in clients] + [other])]
        yield from reversed(waves) if rep == 1 else waves


def packing_cases(url):
    def count(text):
        body = dict(model=MODEL, messages=[dict(role='user', content=text)], max_tokens=96, chat_template_kwargs=TEMPLATE)
        req = urllib.request.Request(url+'/tokenize', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', **auth_headers()})
        with urllib.request.urlopen(req, timeout=20) as reply:
            return json.load(reply)['count']

    words = (' blue', ' red', ' stone', ' green', ' tree', ' book')
    sizes = [(0, 128)]
    for rep in range(1, 8):
        sizes.extend((rep, n) for n in ((128, 129) if rep % 2 else (129, 128)))
    sizes.extend((rep, 16384) for rep in range(1, 4))
    for rep, n in sizes:
        items = []
        for lane in range(4):
            start = 100 * (lane+1)
            question = (f'\n\nList the integers {start} through {start+19}, inclusive, separated by a comma '
                        'and a space. Output only the numbers.')
            prefix = 'Reference labels:'
            base = count(prefix + words[0] + question) - 1
            pad = random.Random(640000+50*rep+lane).choices(words, k=n-base)
            text = prefix + ''.join(pad) + question
            if count(text) != n:
                raise ValueError(f'Failed to build a {n}-token prompt')
            items.append(job(text, 96) | {'start': start})
        yield 'burst' if rep else 'first', n, rep, items
        if rep and n != 16384:
            yield 'burst', n, rep, items[:1]
            yield 'burst', n, rep, items[:2]
            yield 'stagger', n, rep, [r | {'delay': i*.05} for i, r in enumerate(items)]


def timing(rows, kind):
    origin = min(r['sent'] for r in rows)
    last = max(r['first'] for r in rows)
    early, after, stops = [], [], []
    post_join = []
    for lane, row in enumerate(rows):
        current = row['first']
        for gap in row['gaps']:
            (early if current < last else after).append(gap)
            current += gap/1000
            if kind == 'join' and lane < 3 and current > rows[3]['sent']:
                post_join.append(gap)
        stops.append(current)
    if kind == 'join' and not max(r['first'] for r in rows[:3]) < rows[3]['sent'] < min(stops[:3]):
        raise ValueError('The long prompt did not join three streaming peers')
    if kind == 'late' and not all(rows[3]['sent'] < r['sent'] < rows[3]['first'] for r in rows[:3]):
        raise ValueError('The peers did not arrive during the long prompt')
    if kind in ('four', 'stream', 'absent') and max(r['sent'] for r in rows) >= min(r['first'] for r in rows):
        raise ValueError('The requests did not start together')
    values = dict(last_ms=1000*(last-origin), median_ms=1000*median(r['ttft'] for r in rows),
                  end_ms=1000*(max(r['end'] for r in rows)-origin), overlap_ms=1000*max(0, min(stops)-last),
                  early_max_ms=max(early, default=None), after_max_ms=max(after, default=None),
                  over250=sum(g > 250 for g in early+after))
    if not early and not after and all(r['tokens'] == 1 for r in rows):
        duration = rows[0]['ttft'] if len(rows) == 1 else last-origin
        values['input_tps'] = sum(r['prompt'] for r in rows)/duration
    if kind in ('absent', 'join', 'late'):
        peers = rows[:3]
        values['sum_ms'] = 1000*sum(r['end']-r['sent'] for r in rows)
        values['peer_end_ms'] = 1000*(max(r['end'] for r in peers)-min(r['sent'] for r in peers))
        values['peer_max_ms'] = max(g for r in peers for g in r['gaps'])
        values['peer_med_ms'] = 1000*median(r['ttft'] for r in peers)
        if kind != 'absent':
            values['large_ms'] = 1000*rows[3]['ttft']
        if kind == 'join':
            values['peer_post_max_ms'] = max(post_join)
    return {k: round(v, 3) if v is not None else None for k, v in values.items()}


def measure(url, pool, number, kind, n, rep, jobs):
    barrier = threading.Barrier(len(jobs))

    def send(lane):
        spec = jobs[lane]
        burst = 'start' in spec
        tag = 10*number + lane
        opts = dict(chat_template_kwargs=TEMPLATE, top_p=1., top_k=-1, cache_salt=f'probe:{tag}')
        if not burst and (spec['tokens'] > 1 or kind == 'four'):
            opts['ignore_eos'] = True
        messages = [dict(role='user', content=spec['text'])]
        barrier.wait(timeout=20)
        if spec['delay']:
            time.sleep(spec['delay'])
        sent = time.perf_counter()
        r = chat_stream(url, MODEL, messages, max_tokens=spec['tokens'], seed=spec['seed'],
                        temperature=0. if burst else 1., extra=opts, timeout=180)
        end = time.perf_counter()
        if not r.text or r.reasoning or (r.raw_usage.get('prompt_tokens_details') or {}).get('cached_tokens'):
            raise ValueError(f'Expected fresh text without reasoning: {tag}')
        if burst:
            start = spec['start']
            correct = list(map(int, r.text.split(','))) == list(range(start, start+20))
            if r.prompt_tokens != n or r.finish_reason != 'stop' or not correct:
                raise ValueError(f'Incorrect burst response: {tag}')
        elif r.finish_reason != 'length' or r.completion_tokens != spec['tokens']:
            raise ValueError(f'Wrong output length: {tag}')
        return dict(id=tag, lane=lane, sha=hashlib.sha256(spec['text'].encode()).hexdigest(), seed=spec['seed'],
                    sent=sent, first=end-r.total_s+r.ttft_s, end=end, ttft=r.ttft_s, prompt=r.prompt_tokens,
                    answer=hashlib.sha256(r.text.encode()).hexdigest(),
                    tokens=r.completion_tokens, events=r.stream_token_events, gaps=r.stream_gaps_ms)

    rows = list(pool.map(send, range(len(jobs))))
    if n and any(not .95*n <= r['prompt'] <= n for r in (rows[-1:] if kind in ('join', 'late') else rows)):
        raise ValueError(f'Prompt length outside target range: {n}')
    return dict(name=kind, n=n, rep=rep, rows=rows, timing=timing(rows, kind))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['peers', 'packing'])
    parser.add_argument('--port', type=int, default=18690)
    parser.add_argument('--output', type=Path, required=True, help='New JSONL file, one wave per line')
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}'
    cases = list(peer_cases() if args.case == 'peers' else packing_cases(url))
    with args.output.open('x') as log, ThreadPoolExecutor(4) as pool:
        for i, case in enumerate(cases, 1):
            wave = measure(url, pool, i, *case)
            print(json.dumps(wave, allow_nan=False, separators=(',', ':')), file=log, flush=True)
            print(i, *case[:3], len(wave['rows']), wave['timing'], flush=True)
            time.sleep(.15 if args.case == 'peers' else .10)
