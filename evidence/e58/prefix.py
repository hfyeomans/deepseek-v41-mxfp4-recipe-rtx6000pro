"""T7.4f: which pages survive a live placement change? Private two-rank probe."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

from evidence.e58.idle import generate
from evidence.e58.traffic import URL, flush
from evidence.e60.short import prompt
from evidence_manifest import stamp_or_exit
from openai_client import auth_headers


def expected_hit(case, kind):
    if kind in ('purge', 'clear') or (kind == 'keep' and case == 'queue'):
        return 0
    if kind in ('fixed', 'home') and case == 'fork':
        return 1024
    return 768


def follower(index, cut, ready):
    # Signal on actual streamed output, independent of first-token latency.
    n = 512 if cut else 160
    body = dict(model='dsv41-flash-hybrid', temperature=0, seed=5800, stream=True,
                chat_template_kwargs={'thinking': False}, stream_options={'include_usage': True},
                messages=[dict(role='user', content=prompt('short', 4, index, 0))],
                min_tokens=n, max_tokens=n, ignore_eos=True)
    req = urllib.request.Request(URL+'/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', **auth_headers()})
    text = []
    tokens = None
    sent = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=120) as stream:
        for line in stream:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                tokens = chunk['usage']['completion_tokens']
            for choice in chunk['choices']:
                piece = choice['delta'].get('content')
                if piece:
                    text.append(piece)
            if len(text) >= 96:
                ready.set()
                if cut:
                    break
    assert len(text) >= 96 and tokens == (None if cut else n)
    return dict(sent=sent, end=time.perf_counter_ns(), cut=cut, events=len(text),
                digest=hashlib.sha256(''.join(text).encode()).hexdigest())


def waves(pool, case, gap, on_full=None):
    leader = prompt('below', 1, 0, 0)
    if case == 'code':
        leader = ('Write a Python function that returns the first word occurring exactly once. '
                  'Use this sample as test data, without copying it into your answer:\n' +
                  ' '.join(leader.split()[20:850]) + '\nShow the code and tests first.')
    first = [pool.submit(generate, leader, 192 if case == 'cancel' else 160)]
    # Admit the long prefill first so both arms compute the same clean prefix.
    time.sleep(.075)
    ready = [threading.Event() for _ in range(3)]
    first.extend(pool.submit(follower, i, case == 'cancel', event) for i, event in enumerate(ready))
    repeat = leader
    if on_full or case in ('queue', 'fork'):
        for event in ready:
            assert event.wait(90)
    if on_full:
        assert not any(job.done() for job in first)
        on_full()
    if case in ('queue', 'fork'):
        repeat = prompt('below', 1, 1, 0)
        if case == 'fork':
            # Fork inside the last live sliding window. Keep the newline in
            # the instruction and add one page beyond the three clean pages.
            repeat = ' '.join(leader.split(' ')[:810] + repeat.split(' ')[554:])
        first.append(pool.submit(generate, repeat, 48))
    clients = [f.result() for f in first]
    last = max(r['end'] for r in clients)
    time.sleep(max(0, gap/1000 - (time.perf_counter_ns()-last)/1e9))
    answer = generate(repeat, 64)
    return clients, answer


def audit(run):
    case, kind = run['case'], run['kind']
    moving = kind not in ('fixed', 'clear')
    first, answer, ranks = run['first'], run['answer'], run['ranks']
    assert sorted(r['rank'] for r in ranks) == [0, 1]
    assert 0 <= (answer['sent']-max(c['end'] for c in first))/1e6-run['gap'] < 20
    assert answer['tokens'] // 256 == (4 if case == 'fork' else 3)
    assert run['batches'][0] == [1, 1024, 0]
    assert run['batches'][-1][2] == expected_hit(case, kind), run['batches']
    assert first[0]['sent'] < min(r['sent'] for r in first[1:])
    if case == 'cancel':
        assert all(r['cut'] and r['end'] < first[0]['end'] for r in first[1:])
    if len(first) == 5:
        assert first[4]['sent'] < min(r['end'] for r in first[:4])
        assert run['batches'][-2][2] == (768 if case == 'fork' else 0)
    for r in ranks:
        assert r['kind'] == kind and r['admitted'] == len(first)+1 and r['expected'] == len(first)
        assert r['full'] > 64 and 0 < r['proposed'] <= 80
        assert r['moves'] == (min(r['full']-64, r['proposed']) if moving else 0)
        assert r['checked'] == 2*r['moves']
        assert r['begin'] <= r['done'] <= r['released'] < answer['end']
        assert answer['sent'] <= r['next'] <= r['released']
        if kind == 'home':
            assert r['trigger'] == 'queued' and first[4]['sent'] <= r['begin'] <= r['done'] < first[4]['end']
            assert r['done'] <= r['next']
        else:
            assert (r['done'] <= r['next'] if r['trigger'] == 'idle' else r['next'] <= r['begin'])
        if case == 'cancel':
            assert r['solo_steps'] > 0
        if len(first) == 5:
            assert r['fifth'][0] == 4 and r['fifth'][2] > 64
            assert (r['fifth'][1] > 0) == moving
        if moving:
            assert r['counts'] == [r['moves'], 0, 0]
            assert ['finish', 768] in r['blocked']
            assert sum(event == 'prefill' for event, _ in r['blocked']) == (0 if kind == 'home' else len(first)-4)
        else:
            assert not r['blocked']
    for key in ('full', 'proposed', 'moves', 'plan', 'solo_steps', 'trigger', 'blocked'):
        assert ranks[0][key] == ranks[1][key], key


def collect(path, report, trials):
    container = report['evidence']['container_id']

    def command(name):
        subprocess.run(['docker', 'exec', container, 'touch', '/tmp/e58-'+name], check=True)
        flush(URL)

    with ThreadPoolExecutor(5) as pool:
        for case, gap, order in trials:
            for kind in order:
                command('auto')
                command(f'prefix-{kind}-{5 if case in ("queue", "fork") else 4}')
                since = f'{time.time():.9f}'
                first, answer = waves(pool, case, gap)
                command('inspect')
                logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                               text=True, stderr=subprocess.STDOUT)
                ranks = [json.loads(r) for r in re.findall(r'E58 burst (\{[^\n]*\})', logs)]
                batches = re.findall(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),', logs)
                run = dict(case=case, gap=gap, kind=kind, first=first, answer=answer, ranks=ranks,
                           batches=[list(map(int,b)) for b in batches])
                report['runs'].append(run)
                path.write_text(json.dumps(report, allow_nan=False)+'\n')
                print(case, gap, kind, run['batches'], round(answer['ttft_ms']), ranks[0]['moves'], flush=True)
                audit(run)


def main(path, reverse):
    report = dict(runs=[], reverse=reverse)
    stamp_or_exit(report, path, 'e58/prefix.py')
    cases = [('fork', 250), ('cancel', 250), ('repeat', 250), ('repeat', 0),
             ('repeat', 2000), ('code', 250), ('code', 2000), ('queue', 250)]
    order = ['fixed', 'purge', 'keep']
    if reverse:
        order.reverse()
    collect(path, report, [(case, gap, order) for case, gap in cases])
    reference = {(r['case'],r['gap']):r['answer']['digest'] for r in report['runs'] if r['kind']=='fixed'}
    report['changed'] = [(r['case'], r['gap'], r['kind']) for r in report['runs']
                         if r['answer']['digest'] != reference[r['case'],r['gap']]]
    path.write_text(json.dumps(report, allow_nan=False)+'\n')
    if report['changed']:
        print('FAIL return identity:', report['changed'], flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(Path(sys.argv[1]), {'forward':False, 'reverse':True}[sys.argv[2]])
