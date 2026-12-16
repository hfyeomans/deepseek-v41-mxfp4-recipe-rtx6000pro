"""E55g diagnostic client. Only peers replay tokens. Long requests use normal sampling."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import subprocess
import time

from evidence_manifest import stamp_or_exit
from openai_client import chat_stream
from prefill55f import arm, container, disk, out, prepare, text, url

model = 'dsv41-flash-hybrid'
assert arm == 'packed' and os.environ['ENGRAM_PACKED_DIR']

# Tokenize outside the timed window. Check the streamed bytes against an
# independent decode, so ignoring the replay field cannot masquerade as a match.
samples = [text.blob[3000*j:3000*j+1800] for j in range(12)]
fixtures = json.loads(subprocess.check_output(['docker', 'exec', '-i', container, 'python3', '-c', '''
from tokenizers import Tokenizer
import json, sys, glob
tok = Tokenizer.from_file(glob.glob('/hfm/snapshots/8108c1f4*/tokenizer.json')[0])
result = []
for sample in json.load(sys.stdin):
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert len(ids) >= 192
    result.append((tok.decode(ids[:64]), ids[64:192], tok.decode(ids[64:192])))
print(json.dumps(result))
'''], input=json.dumps(samples).encode()))
assert len({x[2] for x in fixtures}) == 12

def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()

def peer(index, at):
    prefix, ids, expected = fixtures[index]
    time.sleep(max(0, at - time.monotonic()))
    start = time.time_ns()
    r = chat_stream(url, model, [{'role': 'user', 'content': 'Continue this code:\n' + prefix}],
                    max_tokens=len(ids), extra={'min_tokens': len(ids), 'ignore_eos': True,
                                                'custom_params': {'e55g': ids}})
    end = time.time_ns()
    assert r.completion_tokens == len(ids) and r.stream_gaps_ms
    assert r.text == expected, (index, repr(r.text[:100]), repr(expected[:100]))
    return dict(fixture=index, start_ns=start, end_ns=end, ttft_s=r.ttft_s,
                prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                ids_sha256=sha(json.dumps(ids)), text_sha256=sha(r.text), gaps=r.stream_gaps_ms)

def measure(i, n, active, state, prompt):
    _, residuals, before = prepare(state)
    with ThreadPoolExecutor(4) as pool:
        origin = time.monotonic() + .03
        jobs = [pool.submit(peer, 4*i+j, origin + .05*j) for j in range(active)]
        if jobs:
            time.sleep(max(0, origin + 1.25 - time.monotonic()))
        reads, total = disk()
        start = time.time_ns()
        r = chat_stream(url, model, [{'role': 'user', 'content': prompt}], max_tokens=1)
        end = time.time_ns()
        after_reads, after_bytes = disk()
        peers = [job.result() for job in jobs]
    assert r.prompt_tokens > 8192 and r.completion_tokens == 1 and r.text
    row = dict(pair=i, target=n, source='repo', state=state, active=active, sha256=sha(prompt),
               start_ns=start, end_ns=end, prompt_tokens=r.prompt_tokens,
               reads=after_reads-reads, read_bytes=after_bytes-total,
               ttft_s=r.ttft_s, prefill_tps=r.prompt_tokens/r.ttft_s, residual_bytes=residuals,
               before=before, text=r.text, peers=peers)
    if active:
        gaps = sorted(g for p in peers for g in p.pop('gaps'))
        for j, p in enumerate(peers):
            assert p['start_ns'] + p['ttft_s']*1e9 < start < p['end_ns'], p
            assert abs((start-p['start_ns'])/1e9 - (1.25-.05*j)) < .03
        row.update(peer_wall_tps=128*active*1e9/(max(p['end_ns'] for p in peers)-min(p['start_ns'] for p in peers)),
                   p95_ms=gaps[math.ceil(.95*len(gaps))-1], max_ms=gaps[-1])
    print(i, n, active, state, r.prompt_tokens, round(r.ttft_s,3), flush=True)
    return row

report = {'storage': arm, 'runs': []}
loads = [4, 0, 3, 1]
for i in range(3):
    for n in (16384, 32768):
        original = text.take(n)
        edit = original[:int(n*3.2)*3//4] + text.take(n//4)
        for active in loads:
            for state, prompt in [('fresh', original), ('warm', edit), ('evicted', edit)]:
                report['runs'].append(measure(i, n, active, state, prompt))
        loads = loads[1:] + loads[:1]
stamp_or_exit(report, out, 'e55/prefill55g.py')
out.write_text(json.dumps(report, indent=1)+'\n')
