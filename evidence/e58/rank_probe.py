"""E58l.1: bracket a TP2 profile with identical unprofiled requests on a private prefix overlay."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

from evidence.e58.idle import generate
from evidence.e58.prefix import audit, waves
from evidence.e58.traffic import URL, flush
from evidence.e60.short import prompt
from evidence_manifest import stamp_or_exit
from openai_client import auth_headers


def trace(kind, width):
    body = dict(output_dir=f'/tmp/ranks/{kind}/c{width}', num_steps=8,
                activities=['CPU', 'GPU'], with_stack=False, record_shapes=False)
    req = urllib.request.Request(URL+'/start_profile', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', **auth_headers()})
    with urllib.request.urlopen(req, timeout=120) as response:
        response.read()


def main(path, kind):
    assert kind in ('fixed', 'keep', 'frozen') and not path.exists()
    report = dict(kind=kind, runs=[])
    stamp_or_exit(report, path, 'e58/rank_probe.py')
    container = report['evidence']['container_id']

    def command(name):
        subprocess.run(['docker', 'exec', container, 'touch', '/tmp/e58-'+name], check=True)
        flush(URL)

    with ThreadPoolExecutor(4) as pool:
        for profile in (False, True, False):
            flush(URL)
            solo = pool.submit(generate, prompt('short', 1, 3, 0), 128)
            if profile:
                time.sleep(.9)
                assert not solo.done()
                trace(kind, 1)
            before = solo.result()
            if kind == 'frozen':
                flush(URL)
            else:
                command('auto')
                command(f'prefix-{kind}-4')
            since = f'{time.time():.9f}'
            first, answer = waves(pool, 'repeat', 0, on_full=(lambda: trace(kind, 4)) if profile else None)
            if kind != 'frozen':
                command('inspect')
            logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                           stderr=subprocess.STDOUT, text=True)
            ranks = [json.loads(r) for r in re.findall(r'E58 burst (\{[^\n]*\})', logs)]
            batches = re.findall(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),', logs)
            run = dict(case='repeat', gap=0, kind=kind, profile=profile, before=before,
                       first=first, answer=answer, ranks=ranks, batches=[list(map(int,b)) for b in batches])
            for row in (before, first[0], answer):
                del row['text']
            report['runs'].append(run)
            path.write_text(json.dumps(report, allow_nan=False)+'\n')
            assert run['batches'] == [[1, 1024, 0], [3, 768, 0], [1, 256, 768]], run['batches']
            if kind != 'frozen':
                audit(run)
            else:
                assert not ranks and 0 <= answer['sent'] - max(r['end'] for r in first) < 20_000_000
            print(kind, profile, 'burst ms', (max(r['end'] for r in first)-first[0]['sent'])/1e6,
                  'return ms', answer['ttft_ms'], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
