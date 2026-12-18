"""E60c: fix the first request before timing the callbacks. PYTHONPATH=.:scripts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
import urllib.request

from evidence.e60.short import URL, check_shape, flush
from evidence_manifest import stamp_or_exit
from openai_client import chat_stream


class TagRequest(urllib.request.BaseHandler):
    # The access log identifies each stream without changing the model input.
    def http_request(self, req):
        if req.full_url == URL + '/v1/chat/completions':
            req.full_url += '?e60=' + str(json.loads(req.data)['seed'])
        return req


def jobs(width, i):
    if width == 1:
        return [(i % 4, i // 4)]
    return [((i+j) % 4, i+2) for j in range(4)]


def prompt(family, index):
    if family == 3:
        return (f'A bag contains {index+3} red and {index+5} blue balls. Draw without replacement. '
                'Find the expected number of color changes. Prove your result and check a small case.')
    task = ('a sparse matrix transpose', 'a weighted round-robin iterator',
            'an undo stack with redo', 'a run-length decoder with a size limit',
            'a streaming histogram with fixed bins', 'a scheduler for non-overlapping meetings',
            'an iterator over unique permutations', 'a case-sensitive prefix search index',
            'a stable merge of sorted linked lists', 'a recursive directory size calculator')[index]
    language = ('Python', 'Rust', 'Go')[family]
    return (f'Implement {task} in {language}. Explain the invariants and complexity. '
            'Include runnable tests for empty inputs, duplicates and boundary cases.')


def request(family, index, start):
    text = prompt(family, index)
    seed = 6100 + family*10 + index
    sent = time.monotonic()
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': text}],
                    max_tokens=448, seed=seed, thinking=family == 3,
                    extra={'ignore_eos': True, 'min_tokens': 448})
    assert r.completion_tokens == 448 and r.stream_gaps_ms and r.decode_tps() > 0
    assert r.reasoning if family == 3 else r.text
    return dict(family=family, index=index, seed=seed, sent_ms=1000*(sent-start),
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), prompt_tokens=r.prompt_tokens,
                digest=hashlib.sha256((r.reasoning+'\0'+r.text).encode()).hexdigest(),
                ttft=r.ttft_s, rate=r.decode_tps(), gaps=r.stream_gaps_ms)


def audit(rows, logs):
    assert all(abs(r['sent_ms'] - (25 if j else 0)) < 10 for j, r in enumerate(rows))
    assert not check_shape([r['prompt_tokens'] for r in rows], logs)
    ids = [int(x) for x in re.findall(r'POST /v1/chat/completions\?e60=(\d+) HTTP/1.1" 200', logs)]
    assert sorted(ids) == sorted(r['seed'] for r in rows)
    assert ids[0] == rows[0]['seed'], (ids, rows[0]['seed'])
    return ids


def main(path):
    report = dict(runs=[], summary={})
    stamp_or_exit(report, path, 'e60/leader.py')
    container = report['evidence']['container_id']
    urllib.request.install_opener(urllib.request.build_opener(TagRequest()))
    for width in (1, 4):
        runs = []
        for i in range(8):
            flush(URL)
            group = jobs(width, i)
            since = f'{time.time():.9f}'
            start = time.monotonic()
            with ThreadPoolExecutor(width) as pool:
                pending = [pool.submit(request, *group[0], start)]
                if width > 1:
                    time.sleep(max(0, start+.025-time.monotonic()))
                    pending.extend(pool.submit(request, *item, start) for item in group[1:])
                rows = [f.result() for f in pending]
            seconds = time.monotonic() - start
            logs = subprocess.check_output(['docker', 'logs', '--since', since, container],
                                           text=True, stderr=subprocess.STDOUT)
            ids = audit(rows, logs)
            runs.append(dict(seconds=seconds, requests=rows, response_order=ids))
            print('C', width, i, ids, round(seconds, 3), flush=True)
        gaps = sorted(t for run in runs for r in run['requests'] for t in r['gaps'])
        report['summary'][width] = dict(wall=448*width*len(runs)/sum(r['seconds'] for r in runs),
                                        decode=median(sum(r['rate'] for r in b['requests']) for b in runs),
                                        p95_ms=gaps[math.ceil(.95*len(gaps))-1], max_ms=gaps[-1])
        report['runs'].extend(runs)
        path.write_text(json.dumps(report, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
