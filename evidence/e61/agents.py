"""E61f: run from the recipe root with PYTHONPATH=scripts. No live filesystem tools."""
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
from types import SimpleNamespace

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

URL = 'http://127.0.0.1:8000'
MODEL = 'dsv41-flash-hybrid'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
bench = runpy.run_path('scripts/bench-humaneval.py')
problems = {bench['task_index'](p['task_id']): p for p in bench['load_problems'](bench['DEFAULT_DATASET'])}


def schedule(block):
    rng = random.Random(6160 + block)
    tasks = list(range(100 + 16 * block, 116 + 16 * block))
    rng.shuffle(tasks)
    sessions = []
    for slot, depth in enumerate(((4, 4, 4, 4), (3, 4, 4, 5), (2, 3, 5, 6))[block]):
        jobs = []
        for turn in range(depth):
            delay = (0, .15, .7, 2)[slot] if not turn else rng.choice((.05, .2, .6, 1, 2, 5))
            jobs.append((tasks.pop(), delay, rng.choice((0, 4, 12, 24, 64))))
        sessions.append(jobs)
    return sessions


def file_turn(task, count):
    # Replay the tool call so a bad tool choice cannot shorten the workload.
    # Only public problem stubs go into the file, never tests or solutions.
    name = problems[task]['entry_point']
    others = [i for i in range(80) if problems[i]['entry_point'] != name]
    rng = random.Random(task)
    stubs = rng.sample(others, count)
    stubs.insert(rng.randrange(count + 1), task)
    text = '\n\n'.join(problems[i]['prompt'].rstrip() for i in stubs)
    path = f'module_{task}.py'
    call = dict(id=f'read_{task}', type='function',
                function=dict(name='read_file', arguments=json.dumps({'path': path})))
    return [dict(role='user', content=f'Read {path}. Implement only {name} from that file. '
                 'Return its complete runnable Python function, including imports, in one ```python code block and nothing else.'),
            dict(role='assistant', content='', tool_calls=[call]),
            dict(role='tool', tool_call_id=call['id'], content=text)]


def replay(sessions):
    def worker(item):
        slot, jobs = item
        history, rows = [], []
        for task, delay, count in jobs:
            turn = file_turn(task, count)
            history.extend(turn)
            time.sleep(delay)
            sent = time.perf_counter() - start
            result = chat_stream(URL, MODEL, history, seed=0, temperature=0, thinking=False, max_tokens=4096)
            end = time.perf_counter() - start
            if not result.completion_tokens or not result.stream_token_events or result.finish_reason not in ('stop', 'length'):
                raise ValueError(f'incomplete response for task {task}: {result.finish_reason}')
            rows.append(dict(task=task, session=slot, delay=delay, sent=sent, end=end,
                             turn_sha=hashlib.sha256(json.dumps(turn).encode()).hexdigest(),
                             history_sha=hashlib.sha256(json.dumps(history).encode()).hexdigest(),
                             ttft=result.ttft_s, tokens=result.completion_tokens, prompt=result.prompt_tokens,
                             events=result.stream_token_events, gaps=result.stream_gaps_ms,
                             finish=result.finish_reason, text=result.text))
            history.append(dict(role='assistant', content=result.text))
        return rows

    with ThreadPoolExecutor(len(sessions)) as pool:
        start = time.perf_counter()
        rows = [row for group in pool.map(worker, enumerate(sessions)) for row in group]
    return rows, max(r['end'] for r in rows)


def summarize(rows, wall, passed):
    changes = sorted((r[key], delta) for r in rows for key, delta in [('sent', 1), ('end', -1)])
    inflight = [0.] * 5
    last = active = 0
    for at, delta in changes:
        inflight[active] += at - last
        active += delta
        last = at
    inflight[0] += wall - last
    service, elapsed = [], []
    for slot in sorted({r['session'] for r in rows}):
        turns = [r for r in rows if r['session'] == slot]
        service.append(sum(r['end'] - r['sent'] for r in turns))
        elapsed.append(turns[-1]['end'] - turns[0]['sent'])

    # A single pause can overlap multiple first-token waits. Count their union.
    waits = sorted((r['sent'], r['sent'] + r['ttft']) for r in rows)
    overlap = 0
    for r in rows:
        end = r['sent'] + r['ttft']
        for gap in r['gaps']:
            start = end
            end += gap / 1000
            if gap > 500:
                for left, right in waits:
                    if left >= end:
                        break
                    overlap += max(0, min(end, right) - max(start, left))
                    start = max(start, right)
    gaps = sorted(g for r in rows for g in r['gaps'])
    turns = [r['end'] - r['sent'] for r in rows]
    good = sum(r['task'] in passed and r['finish'] == 'stop' for r in rows)
    return dict(wall_s=wall, passed=good, correct_h=3600 * good / wall, inflight_s=inflight,
                session_service_s=service, session_wall_s=elapsed, median_turn_s=median(turns),
                worst_turn_s=max(turns), median_ttft_s=median(r['ttft'] for r in rows),
                tokens_per_event=sum(r['tokens'] for r in rows) / sum(r['events'] for r in rows),
                max_gap_ms=max(gaps), p95_ms=gaps[math.ceil(.95 * len(gaps)) - 1],
                p99_ms=gaps[math.ceil(.99 * len(gaps)) - 1], peer_overlap_ms=1000 * overlap,
                wait_ms=sum(g * g for g in gaps) / (2 * sum(gaps)),
                pauses={str(t): [sum(g > t for g in gaps), sum(max(0, g - t) for g in gaps)]
                        for t in (100, 250, 500, 1000)})


def main(out, width):
    path = out / f'agents-c{width}.json'
    folder = path.with_suffix('')
    programs = folder / 'programs'
    report = {'width': width, 'runs': []}
    stamp_or_exit(report, path, 'e61/agents.py')
    programs.mkdir(parents=True)
    for block in range(3):
        sessions = schedule(block)
        for index, group in enumerate([sessions] if width == 4 else [[s] for s in sessions]):
            # Staggered arrivals apply only to competing clients, never to solo.
            if width == 1:
                task, _, count = group[0][0]
                group[0][0] = (task, 0, count)
            flush(URL)
            rows, wall = replay(group)
            for row in rows:
                task = row['task']
                p = problems[task]
                code, _ = bench['extract_program'](p, row['text'])
                (programs / f'{task:03d}.py').write_text(code + '\n\n' + p['test'] + f"\n\ncheck({p['entry_point']})\n")
            report['runs'].append(dict(block=block, index=index, rows=rows, wall=wall))
            path.write_text(json.dumps(report, allow_nan=False) + '\n')
            print('C', width, 'block', block, 'group', index, 'wall', round(wall, 2), flush=True)
    bench['score'](SimpleNamespace(image='dsv41-kt:recipe', timeout=20), folder)
    scores = json.loads((folder / 'results.json').read_text())
    if sorted(map(int, scores)) != list(range(100, 148)):
        raise ValueError('missing or extra scores')
    passed = {int(k) for k, v in scores.items() if v['passed']}
    for run in report['runs']:
        run['stats'] = summarize(run['rows'], run['wall'], passed)
    report['passed'] = sum(run['stats']['passed'] for run in report['runs'])
    report['correct_h'] = 3600 * report['passed'] / sum(run['wall'] for run in report['runs'])
    path.write_text(json.dumps(report, allow_nan=False) + '\n')
    print('passed', report['passed'], 'of 48, correct/h', round(report['correct_h']))


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[2] not in ('1', '4'):
        sys.exit('usage: PYTHONPATH=scripts python3 evidence/e61/agents.py RUN_DIRECTORY 1|4')
    main(Path(sys.argv[1]), int(sys.argv[2]))
