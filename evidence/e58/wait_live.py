"""T7.4f: sample C4 wait on the *same* server with and without a frozen map."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from evidence.e58.idle import generate
from evidence.e60.short import URL, check_shape, flush, prompt
from evidence_manifest import stamp_or_exit


def main(path, start):
    report = dict(runs=[])
    stamp_or_exit(report, path, 'e58/wait_live.py')
    container = report['evidence']['container_id']
    with ThreadPoolExecutor(4) as pool:
        for i in range(start, start + 4):
            flush(URL)
            texts = [prompt('short', 4, i, j) for j in range(4)]
            since = f'{time.time():.9f}'
            jobs = [pool.submit(generate, texts[0], 256)]
            time.sleep(.025)
            jobs.extend(pool.submit(generate, t, 256) for t in texts[1:])
            rows = [f.result() for f in jobs]
            logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                           stderr=subprocess.STDOUT, text=True)
            assert rows[0]['sent'] < min(r['sent'] for r in rows[1:])
            assert not check_shape([r['tokens'] for r in rows], logs)
            for r, text in zip(rows, texts, strict=True):
                r['prompt'] = hashlib.sha256(text.encode()).hexdigest()
                del r['text'], r['gaps_ms']
            report['runs'].append(dict(index=i, requests=rows))
            path.write_text(json.dumps(report, allow_nan=False)+'\n')
            print('C4', i, [r['tokens'] for r in rows], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
