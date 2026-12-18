"""E58i forced first use. Only run on an isolated, seeded arrival overlay."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from evidence.e58.traffic import URL, flush, request
from evidence.e60.short import prompt
from evidence_manifest import stamp_or_exit
from openai_client import chat_stream


def order(reverse):
    arms = ['control', 'drain', 'compactdrain', 'overlap']
    if reverse:
        arms.reverse()
    return arms + arms[::-1]


def check(records, kind, tokens, touched, pairs):
    assert sorted(r['rank'] for r in records) == [0, 1]
    paths = ['lookup'] + ['stage' if tokens >= 1024 else 'lookup'] * 39
    for record in records:
        assert record['kind'] == kind and record['checked'] == touched
        reads = record['read']
        assert [r[0] for r in reads] == paths
        previous = record['submitted_ns']
        if kind != 'control':
            assert 0 < record['reset_ns'] <= previous
        for _, start, wait in reads:
            assert start >= previous and wait >= 0
            previous = start + wait
        if kind != 'overlap':
            assert not record['copies']
            continue
        assert record['pairs'] == pairs
        previous = record['reset_ns']
        for (begin, done), (_, start, wait) in zip(record['copies'], reads, strict=True):
            assert previous <= begin < done <= start + wait
            previous = done
    if kind == 'overlap':
        # Both processes use the same host monotonic clock. A rank can
        # finish its slice on time but release a reader before its peer.
        for i in range(40):
            ready = max(r['start'] + r['copies'][i][1] for r in records)
            released = min(r['start'] + sum(r['read'][i][1:]) for r in records)
            assert ready <= released, (i, ready, released)


def streamed():
    text = prompt('above', 1, 0, 0)
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': text}],
                    max_tokens=32, seed=6000, extra={'min_tokens': 32, 'ignore_eos': True})
    assert r.completion_tokens == 32 and r.text and 1024 <= r.prompt_tokens < 8192
    return dict(prompt_tokens=r.prompt_tokens, ttft=r.ttft_s, gaps=r.stream_gaps_ms,
                digest=hashlib.sha256((r.reasoning+'\0'+r.text).encode()).hexdigest())


def main(output, source, reverse):
    import numpy as np

    layout = json.loads((source/'layout.json').read_text())
    with np.load(source/'placement0.npz') as state:
        assert hashlib.sha256(state['pairs'].tobytes()).hexdigest() == layout['history_sha256']
        pairs = np.bincount(state['pairs'][:, 0], minlength=40).tolist()
    report = dict(source=source.name, layout=layout['map_sha256'], runs=[])
    stamp_or_exit(report, output, 'e58/arrival.py')
    container = report['evidence']['container_id']

    def command(name):
        subprocess.run(['docker', 'exec', container, 'touch', '/tmp/e58-'+name], check=True)
        flush(URL)

    # The caller verified the seeded map and then fully restored it. Rebuild
    # that exact state before each non-control case, outside the client clock.
    reference = {}
    for case in ('short', 'streamed'):
        for kind in order(reverse):
            if kind != 'control':
                command('replay')
            since = f'{time.time():.9f}'
            command(kind)
            client = request(0, 0) if case == 'short' else streamed()
            command('audit')
            logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                           text=True, stderr=subprocess.STDOUT)
            records = [json.loads(r) for r in re.findall(r'E58 arrival (\{[^\n]*\})', logs)]
            check(records, kind, client['prompt_tokens'], layout['touched'], pairs)
            assert re.findall(r'Prefill batch, #new-seq: (\d+), .*?#cached-token: (\d+),', logs) == [('1','0')]
            key = client['prompt_tokens'], client['digest']
            assert reference.setdefault(case, key) == key, (case, kind, 'different first response')
            report['runs'].append(dict(case=case, kind=kind, client=client, ranks=records))
            output.write_text(json.dumps(report, allow_nan=False)+'\n')
            print(case, kind, 'TTFT ms', round(client['ttft']*1000, 2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), {'forward': False, 'reverse': True}[sys.argv[3]])
