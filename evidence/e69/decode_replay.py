"""E69a.3: run on a fresh local server with decode-probe.patch. No timing claims.

Usage: decode_replay.py INPUTS.json RUN
RUN/cid identifies the container. Keep responses and the launch log local.
"""
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from itertools import combinations, zip_longest
from pathlib import Path
from urllib.request import Request, urlopen

from audit_replay import digest, metrics, read_inputs
from prefill_replay import BASE, launches, records


PROMPT = 'Implement a stable topological sort in Python with cycle detection. Return only the code.'


def request(ids, limit, salt):
    body = dict(model='dsv41-flash-hybrid', seed=0, temperature=0, max_tokens=limit, cache_salt=salt)
    if ids is None:
        body.update(messages=[dict(role='user', content=PROMPT)], chat_template_kwargs=dict(enable_thinking=False),
                    logprobs=True, top_logprobs=4, return_token_ids=True)
    else:
        body.update(prompt=ids, logprobs=4, return_tokens_as_token_ids=True)
    endpoint = '/v1/chat/completions' if ids is None else '/v1/completions'
    req = Request(BASE + endpoint, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=90) as response:
        data = json.load(response)
    assert data['timings']['cache_n'] == 0
    choice, = data['choices']
    scores = []
    if ids is None:
        ids = data['prompt_token_ids']
        assert len(ids) == 20 and digest(ids) == next(records('fc2.jsonl'))['prompt']
        tokens = choice['token_ids']
        text = choice['message']['content']
        assert choice['finish_reason'] == 'length' and len(tokens) == limit
        for item in choice['logprobs']['content']:
            top = [(v['logprob'], v['bytes']) for v in item['top_logprobs']]
            assert (item['logprob'], item['bytes']) in top
            scores.append([item['logprob'], top])
    else:
        text = choice['text']
        lp = choice['logprobs']
        tokens = []
        for token, score, top in zip(lp['tokens'], lp['token_logprobs'], lp['top_logprobs'], strict=True):
            assert re.fullmatch(r'token_id:\d+', token) and score == top[token]
            tokens.append(int(token.split(':')[1]))
            scores.append([score, [(v, k) for k, v in top.items()]])
    assert data['usage']['prompt_tokens'] == len(ids) and len(tokens) == len(scores)
    assert choice['finish_reason'] == 'stop' or (choice['finish_reason'] == 'length' and len(tokens) == limit)
    for best, top in scores:
        assert len(top) == 4 and all(-9999 < v <= 1e-4 for v, _ in top) and best == max(v for v, _ in top)
    return dict(n=len(ids), prompt=digest(ids), ids=tokens, scores=scores, finish=choice['finish_reason'],
                text=hashlib.sha256(text.encode()).hexdigest())


def schedule(log, rows):
    prefill = launches(log)
    decode = [[] for _ in rows]
    for line in log.splitlines():
        if line.startswith('E69D '):
            _, _, graph, capacity, slot, gen, start, count = line.split()
            i = int(gen) - 1
            assert graph == 'decode1' and capacity == '1'
            assert slot == '0' and 0 <= i < len(rows) and count == '1'
            assert int(start) == rows[i]['n'] + len(decode[i])
            decode[i].append(graph)
    for plan, steps, row in zip(prefill, decode, rows, strict=True):
        pos = 0
        for name, offset, count in plan:
            assert pos == offset and 0 < count <= int(re.search(r'\d+$', name)[0])
            pos += count
        assert pos == row['n']
        # An EOS can be withheld and one more step may already be in flight.
        n = len(row['ids'])
        if row['finish'] == 'length':
            assert len(steps) == n - 1
        else:
            assert n <= len(steps) <= n + 1
    return prefill, decode


def compare(rows):
    def first_change(values):
        for i, items in enumerate(zip_longest(*values), 1):
            if any(item != items[0] for item in items[1:]):
                return i

    def output(row):
        return row['ids'] + [row['finish']]

    pairs = list(combinations(rows, 2))
    same = [(a, b) for a, b in pairs if a['prefill'] == b['prefill']]
    nonempty = [(a, b) for a, b in pairs if a['ids'] and b['ids']]
    return dict(requests=len(rows), immediate_stops=sum(not r['ids'] for r in rows),
                pairs=len(pairs), same_plan_pairs=len(same), nonempty_pairs=len(nonempty),
                different_pairs=sum(output(a) != output(b) for a, b in pairs),
                different_same_plan=sum(output(a) != output(b) for a, b in same),
                first_different_id=first_change([output(r) for r in rows]),
                first_different_score=first_change([r['scores'] for r in rows]),
                text_variants=len({r['text'] for r in rows}),
                score_variants=len({digest(r['scores']) for r in rows}))


def panel(inputs):
    yield 'warm', None, 1
    for _ in range(64):
        yield 'pair', None, 2
    for _ in range(10):
        yield 'solo', None, 64
    for _ in range(3):
        for name, ids in inputs.items():
            yield name, ids, 32


def run(inputs, out):
    cid = (out / 'cid').read_text().strip()
    assert re.fullmatch('[0-9a-f]{64}', cid)
    assert metrics(out / 'ready.prom')['flare_requests_admitted_total'] == 0
    with (out / 'answers.jsonl').open('x') as f:
        for i, (name, ids, limit) in enumerate(panel(inputs)):
            row = dict(case=name, **request(ids, limit, f'e69-decode-{i}'))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if i in (0, 64, 74, 90, 106, 122):
                print(i + 1, name, flush=True)
    with urlopen(BASE + '/metrics', timeout=10) as response:
        (out / 'answers.prom').write_bytes(response.read())
    logs = subprocess.check_output(['docker', 'logs', cid], stderr=subprocess.STDOUT, text=True)
    (out / 'answers.log').write_text(logs)


def audit(inputs, out):
    rows = list(map(json.loads, (out / 'answers.jsonl').read_text().splitlines()))
    prefill, decode = schedule((out / 'answers.log').read_text(), rows)
    counts = metrics(out / 'answers.prom')
    assert counts['flare_requests_admitted_total'] == counts['flare_requests_completed_total'] == len(rows) == 123
    assert counts['flare_prefill_tokens_total'] == sum(r['n'] for r in rows)
    assert counts['flare_graph_launches_total{kind="prefill"}'] == sum(map(len, prefill))
    assert counts['flare_graph_launches_total{kind="decode"}'] == sum(map(len, decode))
    assert not counts['flare_host_cache_hits_total']
    for kind in ('mixed', 'resume', 'speculative'):
        assert not counts[f'flare_graph_launches_total{{kind="{kind}"}}']
    cases = defaultdict(list)
    for row, plan, steps, (name, ids, limit) in zip(rows, prefill, decode, panel(inputs), strict=True):
        assert row['case'] == name and len(row['ids']) == len(row['scores']) <= limit
        assert row['prompt'] == (digest(ids) if ids is not None else next(records('fc2.jsonl'))['prompt'])
        if name == 'pair':
            assert plan == [['prefill256', 0, 20]] and steps == ['decode1']
        row.update(prefill=plan, decode=steps)
        cases[name].append(row)
    failures = []
    for name, group in cases.items():
        if name == 'warm':
            continue
        result = compare(group)
        print(json.dumps(dict(case=name, **result)))
        if result['different_pairs'] or result['text_variants'] != 1:
            failures.append(name)
    return failures


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O to check the trace and counters')
    source, output = map(Path, sys.argv[1:])
    inputs = read_inputs(source)
    run(inputs, output)
    failures = audit(inputs, output)
    if failures:
        sys.exit(f'Greedy answers changed: {failures}')
