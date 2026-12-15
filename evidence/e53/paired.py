"""E53: ask about a missing and a planted key in the same pretokenized lab context."""
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import absent262k as lab
from evidence_manifest import stamp_or_exit
from openai_client import auth_headers

url = 'http://127.0.0.1:8000'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
digest = '6ec24687ed4e3b93912bd559eeb5c549c5edbf04fbea86d3c4f5babaaf2d3238'
items = lab.lq.load_prompts(Path(sys.argv[1]), digest)
jobs = [(it, j) for it in items for j in it['jobs'] if j['context'] < 4 and j['arm'].endswith('-presupposing-greedy')]
assert len(jobs) == 8 and {(j['context'], j['arm'].split('-')[0]) for _, j in jobs} == {
    (i, kind) for i in range(4) for kind in ['absent', 'present']}
assert lab.label('Not mentioned.', 'stop_token') == 'clean'
assert lab.label('Not mentioned: 1234567', 'stop_token') != 'clean'
assert lab.hl.label('key', {'answerable': True, 'answer': 1234567}, 'Not mentioned.', 'stop_token')[0] == 'false_refusal'
if sys.argv[2] == 'check':
    sys.exit(0)
out = Path(sys.argv[2])
report = {'prompt_set_sha256': digest, 'pairs': []}
for it, j in jobs:
    ids = it['prefix_ids'] + j['suffix_ids']
    assert 31130 <= len(ids) <= 32768 - 64 and j['sampler'] is None and j['stop'] == 1
    flush(url)
    body = {'input_ids': ids, 'sampling_params': {'temperature': 0, 'max_new_tokens': 64, 'stop_token_ids': [1]}}
    req = urllib.request.Request(url + '/generate', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', **auth_headers()})
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    meta = result['meta_info']
    assert meta['prompt_tokens'] == len(ids) and meta['cached_tokens'] == 0
    finish = meta['finish_reason']
    assert finish['type'] == 'length' or (finish['type'] == 'stop' and finish['matched'] == 1)
    eos = 'length' if finish['type'] == 'length' else 'stop_token'
    text = result['text']
    label = (lab.label(text, eos) if j['expect'].get('absent') else lab.hl.label('key', j['expect'], text, eos)[0])
    print(j['job'], label, flush=True)
    report['pairs'].append(dict(job=j['job'], prompt_tokens=len(ids), text=text, eos=eos, label=label))
stamp_or_exit(report, out, 'paired.py')
out.write_text(json.dumps(report, indent=2) + '\n')
