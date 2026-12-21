"""Audit E69a's prefix and document replays. Usage: audit_replay.py inputs.json RUN [RUN ...]"""
import hashlib
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def read_inputs(path):
    inputs = json.loads(path.read_text())
    # These fingerprints predate the selector experiments. Don't regenerate them from this run.
    manifest = Path(__file__).with_name('graph-scores.jsonl')
    expected = [(r['doc'], r['n'], r['ids_hash']) for r in map(json.loads, manifest.read_text().splitlines())
                if r.get('arm') == 'native-obs1' and r.get('replicates') == 3]
    actual = [(name, len(ids), digest(ids)) for name, ids in inputs.items()]
    if len(expected) != 16 or actual != expected:
        raise ValueError('input order, length or token IDs differ from the pinned corpus')
    return inputs


def metrics(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith('flare_'):
            key, value = line.split()[:2]
            values[key] = float(value)
    clamps = [v for k, v in values.items() if k.startswith('flare_sampling_parameter_clamped_total{')]
    if (len(clamps) != 7 or any(clamps) or values['flare_cache_hits_total'] or values['flare_requests_failed_total']
            or values['flare_free_request_slots'] != 4):
        raise ValueError(f'{path.name}: check substitutions, cache, errors and available slots')
    return values


def audit(run, inputs):
    # One slot/generation identifies a single request, even when prefill takes several graphs.
    traces = defaultdict(list)
    for line in (run / 'server.log').read_text().splitlines():
        if line.startswith('E69A '):
            _, _, graph, cap, slot, generation, start, count = line.split()
            traces[slot, generation].append((graph, int(cap), int(start), int(count)))
    plans = list(traces.values())
    if len(plans) != 455:
        raise ValueError(f'{run.name}: expected 455 traced requests')
    docs = [(doc, rep, ids) for rep in range(3) for doc, ids in inputs.items()]
    sizes = (512, 513, 514, 515, 516, 520, 576, 1024, 2048, 3840, 5376)
    prefixes = [(f'{doc}:{n}', rep, inputs[doc][:n])
                for doc, n, rep in itertools.product(('new-e60', 'new-e58'), sizes, range(5))]
    result = {'arm': run.name, 'traced_requests': len(plans)}
    for stage, offset, expected in [('threshold', 17, prefixes), ('scores', 127, docs), ('continuations', 407, docs)]:
        before, after = [metrics(run / f'{stage}-{tag}.prom') for tag in ('pre', 'post')]
        rows = list(map(json.loads, (run / f'{stage}.jsonl').read_text().splitlines()))
        group = plans[offset:offset + len(expected)]
        for key in ('flare_requests_completed_total', 'flare_requests_admitted_total'):
            if before[key] != offset or after[key] != offset + len(expected):
                raise ValueError(f'{stage}: {key} does not match request range')
        for key, count in [('flare_prefill_tokens_total', sum(len(ids) for _, _, ids in expected)),
                           ('flare_graph_launches_total{kind="prefill"}', sum(map(len, group)))]:
            if after[key] - before[key] != count:
                raise ValueError(f'{stage}: {key} does not match trace and corpus')

        pairs = defaultdict(list)
        for (doc, rep, ids), row, plan in zip(expected, rows, group, strict=True):
            if (row['doc'], row['rep'], row['n'], row['ids_hash']) != (doc, rep, len(ids), digest(ids)):
                raise ValueError(f'{stage}: expected {doc} repeat {rep} with pinned IDs')
            scored = stage != 'continuations'
            pos = 0
            for graph, cap, start, count in plan:
                names = [f'scored_prefill{cap}'] if scored else [f'prefill{cap}', f'terminal_prefill{cap}']
                if graph not in names or start != pos or not 0 < count <= cap:
                    raise ValueError(f'{stage}: invalid graph or offset for {doc}')
                pos += count
            values = row['scores'] if scored else row['score']
            if pos != len(ids) or not all(math.isfinite(x) and -9999 < x <= 1e-4 for x in values):
                raise ValueError(f'{stage}: incomplete prefill or invalid log probabilities for {doc}')
            if scored:
                if len(values) != pos - 1:
                    raise ValueError(f'{stage}: missing prompt scores for {doc}')
            elif not (len(values) == len(row['output']) == len(row['margins']) <= 32
                      and all(re.fullmatch(r'token_id:\d+', x) for x in row['output'])
                      and all(x is None or (math.isfinite(x) and x >= 0) for x in row['margins'])
                      and (row['finish'] == 'stop' or (row['finish'] == 'length' and len(values) == 32))):
                raise ValueError(f'{stage}: inconsistent continuation for {doc}')
            pairs[doc].append((plan, row))

        matched = [(a, b) for trials in pairs.values() for (x, a), (y, b) in itertools.combinations(trials, 2) if x == y]
        summary = {'requests': len(rows), 'same_plan': len(matched)}
        if stage == 'continuations':
            nonempty = [(a, b) for a, b in matched if a['output'] and b['output']]
            summary.update(nonempty=len(nonempty), exact_ids=sum(a['output'] == b['output'] for a, b in nonempty),
                           exact_first=sum((a['output'][0], a['score'][0]) == (b['output'][0], b['score'][0])
                                           for a, b in nonempty))
        else:
            summary.update(exact_scores=sum(a['scores'] == b['scores'] for a, b in matched))
        result[stage] = summary
    return result


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    inputs = read_inputs(Path(sys.argv[1]))
    results = [audit(Path(run), inputs) for run in sys.argv[2:]]
    for result in results:
        print(json.dumps(result, separators=(',', ':')))
