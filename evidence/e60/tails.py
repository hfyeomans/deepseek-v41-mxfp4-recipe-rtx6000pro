"""E60d: measure the pause in an active reply as a new prompt arrives. PYTHONPATH=scripts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from crossover import inputs
from evidence_manifest import stamp_or_exit
from openai_client import chat_stream
from short import URL, flush, prompt


def verify(log, size, cutoff):
    chunks = [8192, size-8192] if size > 8192 else [size]
    batches = re.findall(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), '
                         r'#cached-token: (\d+), .*?#running-req: (\d+), .*?#pending-token: (\d+),', log)
    expected = [(1, 256, 0, 0, 0)]
    for n in chunks:
        size -= n
        expected.append((1, (n+255)//256*256, 0, 1, size))
    assert [tuple(map(int, b)) for b in batches] == expected, (batches, expected)
    for rank in (0, 1):
        streamed = re.findall(rf'TP{rank}\] \[KT layerwise prefill\] (\d+) tokens x 40 layers streamed', log)
        assert list(map(int, streamed)) == [n for n in chunks if n >= cutoff], (rank, streamed, chunks)


def send(text, count):
    start = time.monotonic()
    r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': text}],
                    max_tokens=count, extra={'min_tokens': count, 'ignore_eos': True})
    assert r.completion_tokens == count and r.text and r.stream_gaps_ms
    return dict(start=start, end=time.monotonic(), tokens=r.prompt_tokens,
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                output_sha256=hashlib.sha256(r.text.encode()).hexdigest(),
                ttft_ms=1000*r.ttft_s, gaps_ms=r.stream_gaps_ms)


def main(path, boundary):
    report = {'runs': []}
    stamp_or_exit(report, path, 'e60/tails.py')
    cfg = json.loads(path.with_name('manifest.json').read_text())['config']
    assert cfg['KT_GPU_PREFILL_LOG'] == '1' and cfg['CHUNKED_PREFILL_SIZE'] == '8192'
    cutoff = int(cfg['KT_GPU_PREFILL_MIN_TOKENS'])
    assert boundary in (640, 896) and cutoff in (boundary, 1024)
    rng = random.Random(6042)
    with ThreadPoolExecutor(1) as worker:
        for i in range(3):
            sizes = [prefix+n for prefix in (0, 8192) for n in (boundary-1, boundary, 1023, 1024)]
            rng.shuffle(sizes)
            for size in sizes:
                text, = inputs(size, 1, i+3, True)[1]
                flush(URL)
                since = f'{time.time():.9f}'
                job = worker.submit(send, prompt('short', 1, i, 0, True), 96)
                time.sleep(.65)
                arrival = send(text, 16)
                peer = job.result()
                assert peer['tokens'] < 64 and arrival['tokens'] == size
                assert peer['start'] + peer['ttft_ms']/1000 < arrival['start'] < peer['end']
                logs = subprocess.check_output(['docker', 'logs', '--since', since, report['evidence']['container_id']],
                                               stderr=subprocess.STDOUT, text=True)
                trace = [s for s in logs.splitlines() if 'Prefill batch,' in s or 'layers streamed in' in s]
                report['runs'].append(dict(size=size, index=i, arrival=arrival, peer=peer, trace=trace))
                path.write_text(json.dumps(report)+'\n')
                verify('\n'.join(trace), size, cutoff)
                print(size, i, 'TTFT / longest peer gap (ms)', round(arrival['ttft_ms']),
                      round(max(peer['gaps_ms'])), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 640)
