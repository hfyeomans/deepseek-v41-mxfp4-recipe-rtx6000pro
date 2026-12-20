"""E60e: verify natural replies before and during a three-request prefill. PYTHONPATH=scripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import runpy
import subprocess
import time
from types import SimpleNamespace

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream
from short import URL, check_shape, flush


def correct(text, expected):
    parts = re.split(r'\s*,\s*|\s+', text.strip())
    return parts == list(map(str, expected))


def overlap(leader, followers, active):
    return all((row['sent'] > leader['first']) == active and row['first'] < leader['last']
               for row in followers)


def fixtures(snapshot):
    from tokenizers import Tokenizer

    encoder = runpy.run_path(str(snapshot / 'encoding/encoding.py'))
    tokenizer = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(snapshot / 'tokenizer.json')))

    def case(n, prompt, expected):
        def count(text):
            chat = encoder['encode_messages']([dict(role='user', content=text)], 'chat')
            return len(encoder['tokenize_prompt'](chat, tokenizer))

        # The checkpoint encodes colon + newline as one token without the first word.
        base = 'Notes: gray'
        padding = n - count(base + prompt)
        assert padding >= 0
        text = base + ' gray' * padding + prompt
        assert count(text) == n
        return dict(text=text, n=n, expected=expected)

    def lookup(n, rng):
        values = rng.sample(range(100000, 999999), 26)
        lines = [f'{chr(65+i)}: {v}' for i, v in enumerate(values)]
        ids = rng.sample(range(26), 5)
        query = ', '.join(chr(65+i) for i in ids)
        prompt = ('\nDirectory:\n' + '\n'.join(lines) +
                  f'\nLook up {query} in that order. Reply with the five numbers only, separated by commas.')
        return case(n, prompt, [values[i] for i in ids])

    rng = random.Random(6081)
    cells = []
    for index, start in enumerate((101, 301, 501)):
        leader = case(48, f'\nPrint all integers from {start} through {start+59} inclusive, '
                          'in order, separated by commas. No prose.', list(range(start, start+60)))
        for size in (895, 896, 960, 1023, 1024):
            cells.append(dict(size=size, index=index, mode='solo', cases=[lookup(size, rng)]))
            q, r = divmod(size, 3)
            cases = [leader] + [lookup(q + (j < r), rng) for j in range(3)]
            for mode in ('join', 'active'):
                cells.append(dict(size=size, index=index, mode=mode, cases=cases))
    rng.shuffle(cells)
    return cells


def request(case, start, delay):
    time.sleep(max(0, start + delay - time.monotonic()))
    sent = time.monotonic() - start
    r = chat_stream(URL, 'dsv41-flash-hybrid', [dict(role='user', content=case['text'])],
                    max_tokens=256, timeout=60)
    assert r.prompt_tokens == case['n'] and r.stream_gaps_ms and not r.reasoning
    return dict(prompt=hashlib.sha256(case['text'].encode()).hexdigest(), n=r.prompt_tokens,
                sent=sent, first=sent+r.ttft_s, last=sent+r.ttft_s+sum(r.stream_gaps_ms)/1000,
                finish=r.finish_reason, reply=r.text, expected=case['expected'],
                passed=r.finish_reason == 'stop' and correct(r.text, case['expected']))


def trial(cell, cid, cutoff, delay):
    flush(URL)
    since = f'{time.time():.9f}'
    active = cell['mode'] == 'active'
    with ThreadPoolExecutor(len(cell['cases'])) as pool:
        start = time.monotonic() + .05
        jobs = [pool.submit(request, c, start, delay if j else 0) for j, c in enumerate(cell['cases'])]
        rows = [job.result() for job in jobs]
    logs = subprocess.check_output(['docker', 'logs', '--since', since, cid], text=True, stderr=subprocess.STDOUT)
    trace = [s for s in logs.splitlines() if 'Prefill batch,' in s or 'layers streamed in' in s]
    result = dict(size=cell['size'], index=cell['index'], mode=cell['mode'], requests=rows, trace=trace,
                  delay=delay, start=time.time() - (time.monotonic() - start))
    waves = re.findall(r'TP0\] Prefill batch, #new-seq: (\d+),', logs)
    if len(rows) == 4 and waves != ['1', '3']:
        assert sum(map(int, waves)) == 4
        return dict(**result, matched=False)
    check_shape([r['n'] for r in rows], logs, True, cutoff)
    assert all(abs(r['sent'] - (delay if j else 0)) < .01 for j, r in enumerate(rows))
    return dict(**result, matched=overlap(rows[0], rows[1:], active))


def run(path, cells):
    cfg = json.loads((path.parent / 'manifest.json').read_text())['config']
    cutoff = int(cfg['KT_GPU_PREFILL_MIN_TOKENS'])
    assert cutoff in (896, 1024) and cfg['KT_GPU_PREFILL_LOG'] == '1' and cfg['DSPARK'] == '0'
    assert not path.exists() and len(cells) == 45
    report = dict(runs=[])
    stamp_or_exit(report, path, 'e60/overlap_answers.py')
    for cell in cells:
        # A fixed delay can repeatedly straddle the same decode boundary.
        delays = (.500, .507, .514, .521, .528, .535) if cell['mode'] == 'active' else (.025,) * 3
        for delay in delays:
            r = trial(cell, report['evidence']['container_id'], cutoff, delay)
            report['runs'].append(r)
            path.write_text(json.dumps(report, allow_nan=False) + '\n')
            print(r['mode'], r['size'], r['index'], r['matched'], flush=True)
            assert all(row['passed'] for row in r['requests']), 'wrong or truncated answer'
            if r['matched']:
                break
        else:
            raise AssertionError('missing target overlap or admission')


if __name__ == '__main__':
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--snapshot', type=Path)
    mode.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.snapshot:
        inputs = fixtures(args.snapshot)
        with args.inputs.open('x') as f:
            json.dump(inputs, f)
    else:
        run(args.output, json.loads(args.inputs.read_text()))
