"""E55f: track the actual backing files. Direct reads never populate the Linux cache."""
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

from evidence_manifest import ENGRAM_SHARDS, stamp_or_exit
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

arm = os.environ['E55_STORAGE']
report = {'storage': arm, 'runs': []}
container = os.environ['E55_CONTAINER']
packed = sorted((Path(os.environ['OVERLAY_DIR']) / 'python/sglang/build/e55').glob('*.packed'))
if os.environ.get('ENGRAM_PACKED_DIR'):
    packed = [Path(os.environ['ENGRAM_PACKED_DIR']) / (name + '.packed') for name in ENGRAM_SHARDS]

def residency():
    if arm != 'packed' or os.environ.get('ENGRAM_PACKED_DIR'):
        return bench['engram_state']()
    assert len(packed) == 2
    counts = subprocess.check_output(['fincore', '-bn', '-o', 'RES', *packed], text=True).split()
    return [dict(shard=p.name, resident_bytes=int(count), size_bytes=p.stat().st_size)
            for p, count in zip(packed, counts, strict=True)]

def prepare(state):
    prior = residency()
    assert prior and len(prior) == 2
    residuals = []
    if state == 'warm':
        flush(url)
        before = residency()
    else:
        mode = 'reset' if state == 'fresh' else 'evict'
        subprocess.run(['docker', 'exec', '-i', container, 'sh', '-c', 'cat > /tmp/e55-reset'],
                       input=mode.encode(), check=True)
        try:
            flush(url)
        finally:
            subprocess.run(['docker', 'exec', container, 'rm', '/tmp/e55-reset'], check=True)
        # DONTNEED is advisory. Retry before timing, never round a small residue to zero.
        for _ in range(3):
            if arm == 'packed':
                for p in packed:
                    with p.open('rb') as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            else:
                subprocess.run([sys.executable, 'scripts/drop-engram-cache.py', os.environ['SNAPSHOT_DIR']], check=True)
            before = residency()
            assert before and len(before) == 2
            residuals.append([s['resident_bytes'] for s in before])
            if not any(residuals[-1]):
                break
    assert before and len(before) == 2
    for shard in before:
        if state == 'warm' and arm != 'direct':
            assert shard['resident_bytes'] > 0, before
        else:
            assert shard['resident_bytes'] == 0, before
    return prior, residuals, before

def measure(i, n, state, prompt):
    prior, residuals, before = prepare(state)
    reads, total = disk()
    start = time.time_ns()
    r = chat_stream(url, 'dsv41-flash-hybrid', [{'role': 'user', 'content': prompt}], max_tokens=1)
    end = time.time_ns()
    after_reads, after_bytes = disk()
    assert r.prompt_tokens and r.completion_tokens == 1 and r.finish_reason in ('length', 'stop')
    report['runs'].append(dict(pair=i, target=n, source='repo', state=state,
                               sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                               start_ns=start, end_ns=end, prompt_tokens=r.prompt_tokens,
                               reads=after_reads-reads, read_bytes=after_bytes-total,
                               ttft_s=r.ttft_s, prefill_tps=r.prompt_tokens / r.ttft_s,
                               prior=prior, residual_bytes=residuals, before=before, text=r.text))
    print(i, n, state, r.prompt_tokens, round(r.ttft_s, 3), flush=True)

if __name__ == '__main__':
    for i in range(3):
        for n in (16384, 32768):
            prompt = text.take(n)
            edit = prompt[:int(n*3.2)*3//4] + text.take(n//4)
            order = ('warm', 'evicted') if (i + n//16384) % 2 else ('evicted', 'warm')
            for state in order:
                measure(i, n, 'fresh', prompt)
                measure(i, n, state, edit)
    stamp_or_exit(report, out, 'e55/prefill55f.py')
    out.write_text(json.dumps(report, indent=2) + '\n')
