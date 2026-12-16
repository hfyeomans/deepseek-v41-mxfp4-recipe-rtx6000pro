"""E56: one C1 request per stat dump. From the recipe root with PYTHONPATH=scripts."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from urllib.request import Request, urlopen

from evidence_manifest import stamp_or_exit
from openai_client import auth_headers, chat_stream

URL = 'http://127.0.0.1:8000'
TRAIN = ('recipe', 'cpp', 'distinct')
UNSEEN = ('sglang', 'rust', 'go', 'math')


def workloads():
    overlay = Path('../sglang-dsv41-overlay')
    go = Path(subprocess.check_output(['go', 'env', 'GOROOT'], text=True).strip())
    files = {
        'recipe': (Path('scripts'), 'bench-dram.py bench-prefill.py openai_client.py packed_engram.py '
                   'fingerprint-diff.py nll-score.py checkpoint-budget.py summarize-power.py'),
        'sglang': (overlay / 'python/sglang/srt', 'mem_cache/radix_cache.py mem_cache/chunk_cache.py '
                   'mem_cache/allocator/paged.py mem_cache/allocator/token.py managers/detokenizer_manager.py '
                   'managers/schedule_policy.py sampling/sampling_params.py sampling/sampling_batch_info.py'),
        'rust': (overlay / 'experimental/sgl-router/src', 'policies/active_load.rs policies/load_based.rs '
                 'policies/kv_events/tree.rs policies/kv_events/index.rs policies/kv_events/hash.rs '
                 'health/circuit_breaker.rs discovery/static_urls.rs config/types.rs'),
        'go': (go / 'src', 'container/heap/heap.go container/list/list.go sort/sort.go bufio/scan.go '
               'strings/builder.go bytes/buffer.go io/multi.go slices/sort.go'),
    }
    prompts = {family: [f'Review {name}. Explain its data flow, write substantive boundary tests in the '
                        f'same language and explain what each assertion covers. Here is the opening excerpt:\n'
                        + (root / name).read_text()[:6000] for name in names.split()]
               for family, (root, names) in files.items()}
    prompts['distinct'] = runpy.run_path('scripts/bench-decode.py')['DISTINCT_FIXTURES']
    prompts['cpp'] = ['Implement ' + task + ' in modern C++20 with a worked example, edge-case tests '
                      'and an explanation of the time and space bounds.' for task in (
        'a rolling median over the last k samples with duplicates', 'a stable k-way merge of sorted streams',
        'a sparse polynomial supporting addition and multiplication', 'a length-limited circular deque',
        'a union-find with rollback', 'a generic lazy segment tree for range sums',
        'a streaming CSV reader with quoted newlines', 'an iterator over topological order of a DAG')]
    prompts['math'] = ['Solve carefully and show the derivation. ' + task for task in (
        'How many permutations of 10 elements have exactly three fixed points?',
        'Derive the variance of the time to see all six faces on a fair die.',
        'Find the sum of squares of the first 50 Fibonacci numbers modulo 997.',
        'Count tilings of a 3 by 12 rectangle by dominoes in either orientation.',
        'How many necklaces of length 18 with six red and twelve blue beads exist up to rotation?',
        'Find the shortest period of the powers of 7 modulo 2027.',
        'Compute the expected number of fair tosses to observe HTHHT for the first time.',
        'Find the last three nonzero digits of 100 factorial.')]
    assert all(len(prompts[f]) == 8 for f in TRAIN + UNSEEN)
    assert len({p for group in prompts.values() for p in group}) == 56
    return prompts


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def recorder(action):
    req = Request(f'{URL}/{action}_expert_distribution_record', data=b'', headers=auth_headers())
    with urlopen(req, timeout=60) as resp:
        assert resp.status == 200


def main(out):
    report = {'go': subprocess.check_output(['go', 'version'], text=True).strip(),
              'client_sha256': digest(Path(__file__).read_text()), 'runs': []}
    stamp_or_exit(report, out / 'traffic.json', 'e56/record.py')
    cid = report['evidence']['container_id']
    prompts = workloads()
    flush = runpy.run_path('scripts/verify-batch-consistency.py')['flush_cache']
    for family in TRAIN + UNSEEN:
        for i, prompt in enumerate(prompts[family]):
            key = f'{family}-{i}'
            flush(URL)
            recorder('start')
            try:
                r = chat_stream(URL, 'dsv41-flash-hybrid', [{'role': 'user', 'content': prompt}],
                                max_tokens=512, seed=5600+i, thinking=family=='math')
            finally:
                recorder('stop')
            assert 4 < r.prompt_tokens < 8192 and 2 < r.completion_tokens <= 512
            assert r.finish_reason in ('stop','length') and (r.text or r.reasoning)
            recorder('dump')
            dumps = subprocess.check_output(['docker','exec',cid,'sh','-c',
                'ls /tmp/expert_distribution_recorder_*.pt'], text=True).splitlines()
            # Both TP ranks are EP rank 0. Save both copies of the all-reduce
            # for comparison unless their timestamp filenames collided.
            assert len(dumps) in (1, 2), dumps
            hashes = []
            for j, dump in enumerate(dumps):
                path = out / f'{key}-{j}.pt'
                assert not path.exists()
                subprocess.run(['docker','cp',f'{cid}:{dump}',str(path)],check=True)
                with path.open('rb') as f:
                    hashes.append(hashlib.file_digest(f,'sha256').hexdigest())
            subprocess.run(['docker','exec',cid,'rm',*dumps],check=True)
            report['runs'].append(dict(key=key, prompt_sha256=digest(prompt), prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens, finish=r.finish_reason, reasoning_chars=len(r.reasoning),
                output_sha256=digest(json.dumps([r.reasoning,r.text])), dump_sha256=hashes))
            print(key, r.prompt_tokens, r.completion_tokens, r.finish_reason, len(hashes), flush=True)
            (out / 'traffic.json').write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
