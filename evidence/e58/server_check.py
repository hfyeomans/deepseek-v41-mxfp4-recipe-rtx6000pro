"""Cold greedy /generate probes for E58 static, identity, moved and restored states."""
import json
import math
from pathlib import Path
import runpy
import sys
import urllib.request

from evidence_manifest import stamp_or_exit
from openai_client import auth_headers

URL = 'http://127.0.0.1:8000'
flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']


def decode(prompt, batch):
    flush(URL)
    body = dict(text=[prompt] * batch, return_logprob=True, logprob_start_len=-1,
                sampling_params=dict(max_new_tokens=128, temperature=0, ignore_eos=True))
    req = urllib.request.Request(URL+'/generate', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', **auth_headers()})
    with urllib.request.urlopen(req, timeout=180) as response:
        rows = json.load(response)
    if isinstance(rows, dict):
        rows = [rows]
    assert len(rows) == batch
    results = []
    for row in rows:
        meta = row['meta_info']
        out = [[lp, token] for lp, token, _ in meta['output_token_logprobs']]
        assert len(out) == 128 and all(math.isfinite(lp) for lp, _ in out)
        results.append(dict(tokens=meta['prompt_tokens'], output=out))
    return results


def main(path, reference=None):
    code = Path('scripts/verify.py').read_text()
    cases = {}
    for name, size in [('short', 400), ('long', 6800)]:
        prompt = 'Write tests for the following Python code:\n'+code[:size]
        for batch in (1, 4):
            rows = decode(prompt, batch)
            assert all((r['tokens'] >= 1024) == (name == 'long') for r in rows)
            cases[f'{name}-{batch}'] = rows
    report = dict(cases=cases)
    stamp_or_exit(report, path, 'e58/server_check.py')
    path.write_text(json.dumps(report)+'\n')
    if reference:
        expected = json.loads(Path(reference).read_text())['cases']
        assert cases == expected, [k for k in cases if cases[k] != expected[k]]
    print('decode checked:', {k: v[0]['tokens'] for k, v in cases.items()})


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
