"""E58i: time an unflushed return after a four-stream burst on a seeded map."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from evidence.e58.traffic import URL, flush, TASKS
from evidence.e60.short import prompt
from evidence_manifest import stamp_or_exit
from openai_client import chat_stream


def check(records, kind, layout, width):
    assert sorted(r['rank'] for r in records) == [0, 1]
    for r in records:
        assert r['kind'] == kind and r['checked'] == layout['touched']
        assert r['admitted'] == 4 + width and r['full'] > 0
        # The next request can reach a drained scheduler before its first idle tick.
        assert r['next'] <= r['released']
        if 'idle' in r:
            assert r['idle'] <= r['next']
        if kind == 'static':
            assert 'begin' not in r and 'trigger' not in r
            continue
        assert r['begin'] <= r['reset'] < r['done'] <= r['released']
        if kind == 'reset':
            assert 'counts' not in r and r['trigger'] == 'arrival' and r['next'] <= r['begin']
            continue
        assert r['counts'][0] == layout['cross_pairs']
        if kind == 'proactive' and 'idle' in r:
            assert r['trigger'] == 'idle' and r['idle'] <= r['begin'] < r['done'] <= r['next']
        else:
            assert r['trigger'] == 'arrival' and r['next'] <= r['begin']
    if kind in ('reactive', 'proactive'):
        assert records[0]['trigger'] == records[1]['trigger']
        assert records[0]['counts'] == records[1]['counts']


def mismatches(runs):
    # The reference runs last in the reverse order. Keep all observations,
    # including any failure, and compare against the matching static control.
    def response(run):
        return [(r['tokens'], r['digest']) for r in run['second']]

    controls = {(r['case'], r['gap_ms']): response(r) for r in runs if r['kind'] == 'static'}
    return [(r['case'], r['gap_ms'], r['kind']) for r in runs
            if response(r) != controls[r['case'], r['gap_ms']]]


def generate(text, n):
    sent = time.perf_counter_ns()
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': text}],
                    max_tokens=n, seed=5800, extra={'min_tokens': n, 'ignore_eos': True})
    end = time.perf_counter_ns()
    assert r.completion_tokens == n and r.text and r.stream_gaps_ms
    return dict(sent=sent, end=end, tokens=r.prompt_tokens, ttft_ms=r.ttft_s*1000,
                gaps_ms=r.stream_gaps_ms, text=r.text, digest=hashlib.sha256(r.text.encode()).hexdigest())


def main(output, source, reverse):
    layout = json.loads((source/'layout.json').read_text())
    report = dict(source=source.name, layout=layout['map_sha256'], runs=[])
    stamp_or_exit(report, output, 'e58/idle.py')
    container = report['evidence']['container_id']

    def command(name):
        subprocess.run(['docker', 'exec', container, 'touch', '/tmp/e58-'+name], check=True)
        flush(URL)

    short = (f'Implement {TASKS[0]} in Python. State the invariants, explain the complexity, '
             'and write a complete test suite including adversarial edge cases.')
    shared = prompt('below', 1, 0, 0)
    tail = 'Count each color and return JSON:\n' + ' red blue green black'*2060
    busy = [shared] + [prompt('short', 4, j, 0) for j in (0, 1, 2)]
    restart = [prompt('short', 4, j, 0) for j in (4, 5, 6, 8)]
    cases = [('short', ms, [short]) for ms in (0, 250, 2000)]
    cases += [('restart', 0, restart), ('tail', 0, [tail]), ('shared', 2000, [shared])]
    order = ['static', 'reset', 'reactive', 'proactive']
    if reverse:
        order.reverse()
    with ThreadPoolExecutor(4) as pool:
        for case, gap_ms, prompts in cases:
            for kind in order:
                if kind == 'reset' and case not in ('tail', 'shared'):
                    continue
                if kind in ('reactive', 'proactive'):
                    command('replay')
                command(kind)
                since = f'{time.time():.9f}'
                first = list(pool.map(generate, busy, [48]*4))
                end = max(r['end'] for r in first)
                if gap_ms:
                    time.sleep(max(0, (end-time.perf_counter_ns())/1e9 + gap_ms/1000))
                second = list(pool.map(generate, prompts, [64]*len(prompts)))
                command('inspect')
                logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                               text=True, stderr=subprocess.STDOUT)
                records = [json.loads(r) for r in re.findall(r'E58 burst (\{[^\n]*\})', logs)]
                batches = re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),', logs)
                actual = (min(r['sent'] for r in second)-end)/1e6
                report['runs'].append(dict(case=case, gap_ms=gap_ms, actual_ms=actual, kind=kind,
                                           first=first, second=second, ranks=records, batches=batches))
                output.write_text(json.dumps(report, allow_nan=False)+'\n')
                check(records, kind, layout, len(prompts))
                assert abs(actual-gap_ms) < 10 and batches
                assert case != 'short' or second[0]['tokens'] == 36
                assert case != 'tail' or 8192 < second[0]['tokens'] < 9216
                if case == 'shared':
                    assert (int(batches[-1][2]) > 0) == (kind == 'static')
                print(case, gap_ms, kind, records[0].get('trigger', '-'),
                      [round(r['ttft_ms'], 2) for r in second], flush=True)
    report['changed'] = mismatches(report['runs'])
    output.write_text(json.dumps(report, allow_nan=False)+'\n')
    if report['changed']:
        print('FAIL response identity:', report['changed'], flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), {'forward': False, 'reverse': True}[sys.argv[3]])
