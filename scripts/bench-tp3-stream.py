#!/usr/bin/env python3
"""Time the first Linux response payload, first read, SSE data and text on local E71.

Run on a fresh diagnostic server (127.0.0.1:18690), or use --summarize
evidence/e71/qualified-packets.jsonl to reproduce the packet table without a server.
"""
import argparse
import hashlib
import json
import random
import runpy
import socket
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from statistics import median
from time import perf_counter_ns, time_ns

from openai_client import auth_headers

PORT = 18690
MODEL = 'dsv41-flash-hybrid'
SCRIPTS = Path(__file__).resolve().parent
SO_TIMESTAMPNS_NEW = 64  # Linux asm-generic/socket.h, two signed 64-bit values


def wave(prompts, limit, seed, label, repeat):
    barrier = threading.Barrier(len(prompts))

    def request(i):
        prompt = prompts[i]
        body = dict(model=MODEL, messages=[dict(role='user', content=prompt)], max_tokens=limit,
                    stream=True, stream_options=dict(include_usage=True), temperature=1., top_p=1., top_k=-1,
                    chat_template_kwargs=dict(enable_thinking=False), seed=seed+i, ignore_eos=True,
                    cache_salt=f'e71-{label}-{repeat}-{i}')
        data = json.dumps(body).encode()
        conn = HTTPConnection('127.0.0.1', PORT, timeout=180)
        first = event = finish = usage = None
        updates = 0
        headers = {'Content-Type': 'application/json', **auth_headers()}
        barrier.wait(timeout=10)
        start = perf_counter_ns()
        wall = time_ns()
        try:
            conn.connect()
            conn.sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS_NEW, 1)
            conn.request('POST', '/v1/chat/completions', data, headers)
            # Only this connection's first payload byte. Leave the HTTP status line intact.
            byte, ancillary, flags, _ = conn.sock.recvmsg(1, socket.CMSG_SPACE(16), socket.MSG_PEEK)
            read = perf_counter_ns()
            assert byte == b'H' and not flags & socket.MSG_CTRUNC
            stamp, = [v for level, kind, v in ancillary
                      if level == socket.SOL_SOCKET and kind == SO_TIMESTAMPNS_NEW]
            sec, ns = struct.unpack('=qq', stamp)
            rx = sec * 10**9 + ns - wall
            assert abs((time_ns() - wall) - (perf_counter_ns() - start)) < 1_000_000
            with conn.getresponse() as response:
                assert response.status == 200 and response.headers.get_content_type() == 'text/event-stream'
                for raw in response:
                    if not raw.startswith(b'data:'):
                        continue
                    stamp = perf_counter_ns()
                    payload = raw[5:].strip()
                    if payload == b'[DONE]':
                        break
                    event = event or stamp
                    chunk = json.loads(payload)
                    usage = chunk.get('usage') or usage
                    for choice in chunk.get('choices', []):
                        delta = choice.get('delta', {})
                        assert not delta.get('reasoning_content')
                        if delta.get('content'):
                            first = first or stamp
                            updates += 1
                        finish = choice.get('finish_reason') or finish
                else:
                    raise EOFError('incomplete SSE response')
        finally:
            conn.close()
        assert finish == 'length' and usage['completion_tokens'] == limit and updates
        assert not (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
        assert start < start + rx <= read <= event <= first
        return dict(sha=hashlib.sha256(prompt.encode()).hexdigest(), prompt_tokens=usage['prompt_tokens'],
                    output_tokens=limit, updates=updates, first_event_has_content=first == event,
                    start=start, packet_ms=rx/1e6, http_ms=(read-start)/1e6,
                    sse_ms=(event-start)/1e6, ttft_ms=(first-start)/1e6)

    with ThreadPoolExecutor(len(prompts)) as pool:
        rows = list(pool.map(request, range(len(prompts))))
    earliest = min(r['start'] for r in rows)
    for row in rows:
        row['dispatch_ms'] = (row.pop('start') - earliest) / 1e6
    return rows


def boundary(i):
    make = runpy.run_path(str(SCRIPTS / 'stress-kv-full.py'))['make_prompt']
    text = make(266000, random.Random(6910+i))
    body = dict(model=MODEL, messages=[dict(role='user', content=text)],
                chat_template_kwargs=dict(enable_thinking=False), max_tokens=1024)
    conn = HTTPConnection('127.0.0.1', PORT, timeout=60)
    try:
        conn.request('POST', '/tokenize', json.dumps(body).encode(), {'Content-Type': 'application/json', **auth_headers()})
        with conn.getresponse() as resp:
            assert resp.status == 200, resp.status
            missing = 261120 - json.load(resp)['count']
    finally:
        conn.close()
    assert 0 < missing < 5000
    prefix, question = text.rsplit('\n\n', 1)
    rng = random.Random(6940+i)
    extra = ''.join(rng.choice((' blue', ' red', ' stone', ' green', ' tree', ' book')) for _ in range(missing))
    return prefix + extra + '\n\n' + question


def benchmark():
    fixtures = runpy.run_path(str(SCRIPTS / 'bench-decode.py'))['DISTINCT_FIXTURES']
    make = runpy.run_path(str(SCRIPTS / 'bench-prefill.py'))['make_prompt']
    ref = list(map(json.loads, (SCRIPTS.parent / 'evidence/e71/first.jsonl').read_text().splitlines()))

    def measure(label, rep, prompts, limit, expected=None):
        rows = wave(prompts, limit, 4242+100*rep, label, rep)
        if expected:
            for row, source in zip(rows, expected, strict=True):
                assert row['sha'] == source['sha'] and row['prompt_tokens'] == source.get('prompt', source.get('tokens'))
        print(json.dumps(dict(test=label, clients=len(rows), rep=rep, rows=rows), separators=(',', ':')), flush=True)

    measure('warmup', 0, ['What is 17 times 19?'], 8)
    for c in [1, 2, 4]:
        for rep in range(3):
            measure(f'short{c}', rep, [fixtures[(6+i) % len(fixtures)] for i in range(c)], 128)
    for item in ref:
        if item['test'] == 'prefill':
            n = item['target']
            for rep, source in enumerate(item['rows']):
                measure(str(n), rep, [make(n, random.Random(1000*n+777+rep))], 1, [source])
    for rep in range(3):
        measure('16k-wave', rep, [make(16384, random.Random(6940+10*rep+i)) for i in range(4)], 1)
    prompts = [boundary(i) for i in range(4)]
    sources, = [item['rows'] for item in ref if item['test'] == 'boundary']
    for rep in range(3):
        measure('261120', rep, [prompts[rep]], 1, [sources[rep]])
    measure('full-wave', 0, prompts, 1024, sources)


def summarize(path):
    groups = {}
    with path.open() as f:
        for item in map(json.loads, f):
            if item['test'] in ('timing', 'warmup'):
                continue
            rows = item['rows']
            if 'packet_ms' not in rows[0]:  # The first pass captured only userspace times.
                continue
            assert len(rows) == item['clients']
            assert all(0 < r['packet_ms'] <= r['http_ms'] <= r['sse_ms'] <= r['ttft_ms'] for r in rows)
            waves = groups.setdefault(item['test'], [])
            assert item['rep'] == len(waves)
            waves.append(rows)
    if not groups:
        raise ValueError('No packet measurements')
    for name, waves in groups.items():
        requests = [r for rows in waves for r in rows]
        times = {k: median(r[k] for r in requests) for k in ('packet_ms', 'http_ms', 'sse_ms', 'ttft_ms')}
        last = [max(r['dispatch_ms'] + r['ttft_ms'] for r in rows) for rows in waves]
        result = dict(test=name, waves=len(waves), requests=len(requests), **times, last_ms=median(last))
        if not name.startswith('short'):
            result['input_tps'] = median(1000 * sum(r['prompt_tokens'] for r in rows) / t
                                         for rows, t in zip(waves, last, strict=True))
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to check response integrity')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize', type=Path, metavar='JSONL')
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        benchmark()
