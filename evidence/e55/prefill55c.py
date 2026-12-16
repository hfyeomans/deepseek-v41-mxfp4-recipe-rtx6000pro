"""Measure a fresh repository request alone or behind four active decodes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import time

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream

url = 'http://127.0.0.1:8000'
model = 'dsv41-flash-hybrid'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
state = runpy.run_path('scripts/bench-prefill.py')['engram_state']
fixtures = runpy.run_path('scripts/bench-decode.py')['DISTINCT_FIXTURES']
files = subprocess.check_output(['git', 'ls-files', 'scripts/*.py', 'docs/*.md'], text=True).splitlines()
text = runpy.run_path('scripts/bench-engram-warmth.py')['RealText']([Path(p) for p in files])
out = Path(sys.argv[1])


def disk():
    reads, _, sectors = map(int, Path('/sys/class/block/nvme1n1p2/stat').read_text().split()[:3])
    return reads, sectors * 512


def peer(index):
    prompt = fixtures[index % len(fixtures)]
    start = time.time_ns()
    r = chat_stream(url, model, [{'role': 'user', 'content': prompt}], max_tokens=128,
                    extra={'min_tokens': 128, 'ignore_eos': True})
    end = time.time_ns()
    assert r.completion_tokens == 128 and r.stream_gaps_ms and r.text
    return dict(fixture=index % len(fixtures), start_ns=start, end_ns=end, ttft_s=r.ttft_s,
                completion_tokens=r.completion_tokens, text_sha256=hashlib.sha256(r.text.encode()).hexdigest(),
                decode_tps=r.decode_tps(), gaps_ms=r.stream_gaps_ms)


def measure(i, n, queued):
    prompt = text.take(n)
    flush(url)
    before = state()
    assert len(before) == 2
    with ThreadPoolExecutor(4) as pool:
        jobs = []
        if queued:
            jobs = [pool.submit(peer, 4*i+j) for j in range(4)]
            time.sleep(1.25)
            assert not any(job.done() for job in jobs)
        reads, total = disk()
        start = time.time_ns()
        r = chat_stream(url, model, [{'role': 'user', 'content': prompt}], max_tokens=1)
        end = time.time_ns()
        after_reads, after_bytes = disk()
        peers = [job.result() for job in jobs]
    assert r.prompt_tokens and r.completion_tokens == 1 and r.stream_token_events and r.text
    row = dict(pair=i, target=n, source='repo', state='queued' if queued else 'idle',
               sha256=hashlib.sha256(prompt.encode()).hexdigest(), start_ns=start, end_ns=end,
               prompt_tokens=r.prompt_tokens, reads=after_reads-reads, read_bytes=after_bytes-total,
               ttft_s=r.ttft_s, prefill_tps=r.prompt_tokens/r.ttft_s, before=before, text=r.text, peers=peers)
    if queued:
        assert all(p['start_ns'] + p['ttft_s']*1e9 < start < p['end_ns'] for p in peers)
        gaps = sorted(g for p in peers for g in p['gaps_ms'])
        row.update(peer_wall_tps=512e9/(max(p['end_ns'] for p in peers)-min(p['start_ns'] for p in peers)),
                   p95_ms=gaps[math.ceil(.95*len(gaps))-1], max_ms=gaps[-1])
    print(i, n, row['state'], r.prompt_tokens, round(r.ttft_s,3), 'peer max ms', round(row.get('max_ms',0),2), flush=True)
    return row


runs = [measure(i, n, queued) for i in range(3) for n in (16384, 32768)
        for queued in ((True, False) if (i+n//16384)%2 else (False, True))]
report = {'runs': runs}
stamp_or_exit(report, out, 'e55/prefill55c.py')
out.write_text(json.dumps(report, indent=2)+'\n')
