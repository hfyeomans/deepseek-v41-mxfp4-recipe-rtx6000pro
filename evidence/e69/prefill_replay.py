"""E69a.3: run the prefill-only panel on a fresh local schedule-probe server.

Usage: prefill_replay.py INPUTS.json HOLDOUTS.json RUN
RUN/cid identifies the diagnostic container. Mount RUN/probe there as /probe:ro.
"""
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from audit_replay import digest, metrics, read_inputs


BASE = 'http://127.0.0.1:18690'


def records(name):
    return map(json.loads, Path(__file__).with_name(name).read_text().splitlines())


def panel(inputs, holdouts):
    for rep in range(3):
        for doc, ids in inputs.items():
            yield doc, ids, rep, None, False, 0

    docs = dict(inputs)
    for name, case in holdouts.items():
        if name in docs:
            assert docs[name] == case['ids']
        docs[name] = case['ids']
    expected = {r['case']: r['input'] for r in records('holdout-live.jsonl') if 'width' in r}
    assert {name: digest(docs[name]) for name in holdouts} == expected
    ids = docs['04-benchmarks']
    rng = random.Random(6904)
    for i in range(6):
        a, b = rng.sample(range(len(ids) - 509, len(ids) - 1), 2)
        swapped = ids.copy()
        swapped[a], swapped[b] = ids[b], ids[a]
        docs[f'swap{i + 1}'] = swapped
    for row in records('suffix-live.jsonl'):
        if 'width' in row:
            assert digest(docs[row['case']]) == row['ids']

    # Run the original disagreements first. Extend the same plans to the holdouts.
    original = [(r['doc'], r['plan']) for r in records('sum3.jsonl') if r.get('test') == 'winner_by_schedule']
    paths = original.copy()
    for doc in holdouts:
        paths.extend((doc, p) for name, p in original if name == 'new-e58' and (doc, p) not in original)
    for i in range(6):
        paths.extend((f'swap{i + 1}', p) for name, p in original if name == '04-benchmarks' and p[-1][2] == 509)
    assert len(original) == 10 and len(paths) == len({(d, digest(p)) for d, p in paths}) == 43
    for rep, order in enumerate([paths, reversed(paths)]):
        for doc, plan in order:
            yield doc, docs[doc], rep, plan, False, 0

    scored = [r for r in records('sum3.jsonl') if r.get('test') == 'scored' and r['n'] in (520, 2048)]
    assert len(scored) == 4
    for rep, temp in enumerate((0, 1, 1, 0)):
        for row in (scored if rep < 2 else reversed(scored)):
            prefix = docs[row['doc']][:row['n']]
            assert digest(prefix) == row['ids']
            yield row['doc'], prefix, rep, row['graphs'], True, temp


def request(ids, scored, temp, salt):
    params = dict(model='dsv41-flash-hybrid', prompt=ids, seed=0, temperature=temp, max_tokens=1, cache_salt=salt)
    if scored:
        params.update(prompt_logprobs=0)
    else:
        params.update(logprobs=4, return_tokens_as_token_ids=True)
    req = Request(BASE + '/v1/completions', json.dumps(params).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=90) as response:
        data = json.load(response)
    assert data['timings']['cache_n'] == 0 and data['usage']['prompt_tokens'] == len(ids)
    choice, = data['choices']
    if scored:
        rows = choice['prompt_logprobs']
        assert rows[0] is None and len(rows) == len(ids)
        scores = [r[str(t)]['logprob'] for r, t in zip(rows[1:], ids[1:], strict=True)]
        assert all(-9999 < v <= 1e-4 for v in scores)
        return dict(scores=scores)
    lp = choice.get('logprobs')
    if choice['finish_reason'] == 'stop':
        assert not choice['text'] and (not lp or not lp['tokens'])
        return dict(finish='stop', token=None, score=None, top={})
    assert choice['finish_reason'] == 'length'
    token, = lp['tokens']
    top, = lp['top_logprobs']
    score, = lp['token_logprobs']
    assert len(top) == 4 and all(-9999 < v <= 1e-4 for v in top.values())
    assert re.fullmatch(r'token_id:\d+', token) and score == max(top.values()) == top[token]
    return dict(finish='length', token=token, score=score, top=top)


def launches(log):
    groups = defaultdict(list)
    for line in log.splitlines():
        if line.startswith('E69A '):
            _, _, graph, capacity, slot, generation, start, count = line.split()
            assert slot == '0' and graph.endswith('prefill' + capacity)
            groups[int(generation)].append([graph, int(start), int(count)])
    assert list(groups) == list(range(1, len(groups) + 1))
    return list(groups.values())


def compare(rows, plans):
    by_plan = defaultdict(set)
    winners = defaultdict(set)
    for row, steps in zip(rows, plans, strict=True):
        key = row['doc'], row['n'], digest(steps)
        if 'scores' in row:
            by_plan[key].add(digest(row['scores']))
        else:
            by_plan[key].add((row['token'], tuple(sorted(row['top'].items()))))
            winners[row['doc']].add(row['token'])
    unstable = sorted({doc for (doc, _, _), results in by_plan.items() if len(results) != 1})
    changed = sorted(doc for doc, tokens in winners.items() if len(tokens) != 1)
    return dict(nonrepeating_scores=unstable, changed_winners=changed)


def run(inputs, holdouts, out):
    cid = (out / 'cid').read_text().strip()
    assert re.fullmatch('[0-9a-f]{64}', cid)
    widths = out / 'probe/widths'
    assert not widths.exists()

    def counters(name):
        path = out / name
        with urlopen(BASE + '/metrics', timeout=10) as response:
            path.write_bytes(response.read())
        return metrics(path)

    cases = list(panel(inputs, holdouts))
    assert len(cases) == 150 and counters('before.prom')['flare_requests_admitted_total'] == 0
    rows = []
    with (out / 'one.jsonl').open('x') as ordinary, (out / 'forced.jsonl').open('x') as forced:
        for i, (doc, ids, rep, plan, scored, temp) in enumerate(cases):
            if plan:
                widths.write_text(json.dumps([[start, int(re.search(r'\d+$', g)[0])] for g, start, _ in plan]))
            try:
                result = request(ids, scored, temp, f'e69-prefill-{i}')
            finally:
                if plan:
                    widths.unlink()
            row = dict(doc=doc, ids=digest(ids), n=len(ids), rep=rep, temp=temp, plan=plan, scored=scored, **result)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=forced if plan else ordinary, flush=True)
            if (i + 1) % 10 == 0:
                print(i + 1, doc, flush=True)

    logs = subprocess.check_output(['docker', 'logs', cid], stderr=subprocess.STDOUT, text=True)
    actual = launches(logs)
    for (doc, ids, _, plan, _, _), steps in zip(cases, actual, strict=True):
        pos = 0
        for graph, start, n in steps:
            assert pos == start and 0 < n <= int(re.search(r'\d+$', graph)[0])
            pos += n
        assert pos == len(ids) and (plan is None or steps == plan), (doc, plan, steps)
    after = counters('after.prom')
    assert after['flare_requests_admitted_total'] == after['flare_requests_completed_total'] == len(cases)
    assert after['flare_prefill_tokens_total'] == sum(len(r[1]) for r in cases)
    assert after['flare_graph_launches_total{kind="prefill"}'] == sum(map(len, actual))
    for kind in ('mixed', 'resume', 'speculative', 'decode'):
        assert not after[f'flare_graph_launches_total{{kind="{kind}"}}']
    failures = compare(rows, actual)
    print(json.dumps(failures))
    if any(failures.values()):
        sys.exit(1)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O to check the trace and counters')
    source, holdout, output = map(Path, sys.argv[1:])
    run(read_inputs(source), json.loads(holdout.read_text()), output)
