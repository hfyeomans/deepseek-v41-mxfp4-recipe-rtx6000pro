#!/usr/bin/env python3
"""Run the pinned GSM8K split on TP3, or regrade two captures.

Use greedy decoding for repeatability. The E70 draft comparison explicitly
samples at temperature 1. Keep captures local: each line includes the full
response. See evidence/e71 for the data pin and commands.
"""
import argparse
import hashlib
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai_client import chat_stream, get_json

DATA_SHA = '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
MODEL = 'dsv41-flash-hybrid'
INSTRUCTION = ('Solve this math problem. Show a short calculation. End with exactly one line '
               'of the form #### <integer> with no units or punctuation after the number.\n\n')


def final_integer(text):
    if text.count('####') != 1:
        return None
    match = re.fullmatch(r'#### (-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))', text.strip().splitlines()[-1])
    return match[1].replace(',', '') if match else None


def grade(expected, rows):
    rows = sorted(rows, key=lambda r: r['index'])
    if [r['index'] for r in rows] != list(range(len(expected))):
        raise ValueError('Expected one response per test item')
    answers = [final_integer(r['text']) for r in rows]
    failed = [i for i, r in enumerate(rows) if r['finish'] != 'stop' or answers[i] != expected[i]]
    return dict(failed=failed, answers=answers, texts=[r['text'] for r in rows],
                usage=[(r['inputs'], r['outputs']) for r in rows], finish=[r['finish'] for r in rows])


def compare(a, b):
    def changed(field):
        return [i for i, (x, y) in enumerate(zip(a[field], b[field], strict=True)) if x != y]

    return dict(changed_text=changed('texts'), changed_answer=changed('answers'),
                changed_verdict=sorted(set(a['failed']) ^ set(b['failed'])),
                changed_usage=changed('usage'), changed_finish=changed('finish'))


def load(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_SHA:
        raise ValueError('Expected the pinned OpenAI GSM8K test.jsonl')
    problems = list(map(json.loads, data.splitlines()))
    return [INSTRUCTION + x['question'] for x in problems], [final_integer(x['answer']) for x in problems]


def generate(url, prompts, reverse, path, *, temperature=0., seed=0):
    model, = get_json(url + '/v1/models')['data']
    limits = model['flare']['sampling_ranges']['temperature']
    if model['id'] != MODEL or not limits or not limits['min'] <= temperature <= limits['max']:
        raise ValueError(f'Expected {MODEL} with support for temperature {temperature}')
    order = range(len(prompts))
    if reverse:
        order = reversed(order)
    salt = time.time_ns()

    def one(i):
        prompt = prompts[i]
        r = chat_stream(url, MODEL, [dict(role='user', content=prompt)], max_tokens=1024,
                        temperature=temperature, seed=seed, thinking=False, timeout=180,
                        extra=dict(top_p=1., top_k=-1, chat_template_kwargs=dict(enable_thinking=False),
                                   cache_salt=f'gsm8k-{salt}-{i}'))
        if (r.reasoning or not r.prompt_tokens or r.completion_tokens is None or
                r.finish_reason not in ('length', 'stop') or
                (r.raw_usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)):
            raise ValueError(f'Unexpected thinking, usage, stop or cache hit at item {i}')
        return dict(index=i, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), text=r.text,
                    temperature=temperature, seed=seed,
                    finish=r.finish_reason, inputs=r.prompt_tokens, outputs=r.completion_tokens,
                    ttft_s=r.ttft_s, elapsed_s=r.total_s)

    with path.open('x') as f:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(one, order):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
        return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:18690')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--temperature', type=float, choices=(0., 1.), default=0.)
    parser.add_argument('--seed', type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--compare', type=Path, nargs=2)
    args = parser.parse_args()
    prompts, expected = load(args.dataset)
    if args.output:
        wall = generate(args.url, prompts, args.reverse, args.output, temperature=args.temperature, seed=args.seed)
    results = []
    for path in args.compare or [args.output]:
        rows = list(map(json.loads, path.read_text().splitlines()))
        result = grade(expected, rows)
        for row in rows:
            if hashlib.sha256(prompts[row['index']].encode()).hexdigest() != row['prompt_sha256']:
                raise ValueError(f"Changed prompt at item {row['index']}")
        results.append(result)
        summary = dict(dataset_sha256=DATA_SHA, correct=len(rows)-len(result['failed']), n=len(rows),
                       failed=result['failed'], invalid=result['answers'].count(None),
                       truncated=sum(r['finish'] == 'length' for r in rows),
                       tokens=sum(r['outputs'] for r in rows), median_ttft_s=statistics.median(r['ttft_s'] for r in rows))
        if args.output:
            summary.update(temperature=args.temperature, seed=args.seed, reverse=args.reverse,
                           wall_s=wall, wall_tps=summary['tokens']/wall, correct_per_hour=3600*summary['correct']/wall)
        print(json.dumps(summary, allow_nan=False))
    if args.compare:
        print(json.dumps(compare(*results)))


if __name__ == '__main__':
    main()
