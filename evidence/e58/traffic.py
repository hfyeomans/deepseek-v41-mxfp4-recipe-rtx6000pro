"""Fixed-length alternating traffic for the E58 live screen. PYTHONPATH=scripts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import median
import sys
import time

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

URL = 'http://127.0.0.1:8000'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
TASKS = ('an expiring dictionary with a fake clock', 'a parser for multiline CSV fields',
         'a queue that coalesces duplicate jobs', 'a weighted reservoir sampler',
         'a bounded ring buffer with backpressure', 'a stable partition of linked nodes',
         'a streaming merge of timestamped events', 'a topological sort that returns a cycle',
         'a byte reader that splits UTF-8 across chunks', 'a set of disjoint intervals')


def request(family, index):
    if family == 3:
        prompt = (f'Derive the expected number of fair die rolls to see {index+3} consecutive '
                  'sixes. Give two independent derivations and a numerical check.')
    else:
        language = ('Python', 'Rust', 'Go')[family]
        prompt = (f'Implement {TASKS[index]} in {language}. State the invariants, explain the complexity, '
                  'and write a complete test suite including adversarial edge cases.')
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': prompt}],
                    max_tokens=448, seed=5800+10*family+index, thinking=family == 3,
                    extra={'ignore_eos': True, 'min_tokens': 448})
    assert r.completion_tokens == 448 and r.stream_gaps_ms and r.decode_tps() > 0
    assert r.reasoning if family == 3 else r.text
    return dict(family=family, index=index, prompt_tokens=r.prompt_tokens, ttft=r.ttft_s,
                digest=hashlib.sha256((r.reasoning+'\0'+r.text).encode()).hexdigest(),
                rate=r.decode_tps(), gaps=r.stream_gaps_ms)


def main(path, widths=(1, 4)):
    report = {'runs': [], 'summary': {}}
    stamp_or_exit(report, path, 'e58/traffic.py')
    for c in widths:
        runs = []
        for i in range(8):
            flush(URL)
            jobs = [(i % 4, i // 4)] if c == 1 else [((i+j) % 4, i+2) for j in range(4)]
            start = time.perf_counter()
            with ThreadPoolExecutor(c) as pool:
                rows = [f.result() for f in [pool.submit(request, *job) for job in jobs]]
            runs.append(dict(seconds=time.perf_counter()-start, requests=rows))
        gaps = sorted(t for run in runs for r in run['requests'] for t in r['gaps'])
        stats = dict(wall=448*c*len(runs)/sum(r['seconds'] for r in runs),
                     decode=median(sum(x['rate'] for x in r['requests']) for r in runs),
                     p95_ms=gaps[math.ceil(.95*len(gaps))-1], max_ms=max(gaps))
        print('C', c, stats, flush=True)
        report['runs'].extend(runs)
        report['summary'][c] = stats
        path.write_text(json.dumps(report)+'\n')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    elif len(sys.argv) == 3 and sys.argv[2] in ('1', '4'):
        main(Path(sys.argv[1]), (int(sys.argv[2]),))
    else:
        sys.exit('usage: traffic.py OUTPUT.json [1|4]')
