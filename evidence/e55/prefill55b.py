"""E55b: compare fresh and repeated code, then revised code after targeted eviction."""
import hashlib
import json
import os
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

out = Path(sys.argv[1])
url = 'http://127.0.0.1:8000'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
bench = runpy.run_path('scripts/bench-prefill.py')
files = subprocess.check_output(['git', 'ls-files', 'scripts/*.py'], text=True).splitlines()
text = runpy.run_path('scripts/bench-engram-warmth.py')['RealText']([Path(p) for p in files])
assert len(text.blob) >= 589824

def disk():
    reads, _, sectors = map(int, Path('/sys/class/block/nvme1n1p2/stat').read_text().split()[:3])
    return reads, sectors * 512

report = {'runs': []}
edits = []

def measure(i, n, source, state, prompt):
    flush(url)
    before = bench['engram_state']()
    assert before and len(before) == 2
    reads, total = disk()
    start = time.time_ns()
    r = chat_stream(url, 'dsv41-flash-hybrid', [{'role': 'user', 'content': prompt}], max_tokens=1)
    end = time.time_ns()
    after_reads, after_bytes = disk()
    assert r.prompt_tokens and r.completion_tokens == 1 and r.finish_reason in ('length', 'stop')
    report['runs'].append(dict(pair=i, target=n, source=source, state=state,
                               sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                               start_ns=start, end_ns=end, prompt_tokens=r.prompt_tokens,
                               reads=after_reads-reads, read_bytes=after_bytes-total,
                               ttft_s=r.ttft_s, prefill_tps=r.prompt_tokens / r.ttft_s,
                               before=before, text=r.text))
    print(i, n, source, state, r.prompt_tokens, round(r.ttft_s, 3), flush=True)

for i in range(3):
    for n in (16384, 32768):
        seed = 777 + 1000 * n + i
        measure(i, n, 'synthetic', 'fresh', bench['make_prompt'](n, random.Random(seed)))
        prompt = text.take(n)
        for state in ('fresh','repeat'):
            measure(i, n, 'repo', state, prompt)
        edits.append((i, n, prompt[:int(n*3.2)*3//4] + text.take(n//4)))
report['prior_to_drop'] = bench['engram_state']()
subprocess.run([sys.executable, 'scripts/drop-engram-cache.py', os.environ['SNAPSHOT_DIR']], check=True)
for i,n,prompt in edits:
    measure(i, n, 'repo', 'edit', prompt)
stamp_or_exit(report, out, 'e55/prefill55b.py')
out.write_text(json.dumps(report, indent=2) + '\n')
