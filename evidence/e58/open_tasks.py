"""Check the two open-ended E57 reasoning answers offline, separately from HumanEval."""
import json
from pathlib import Path
import re
import subprocess
import sys


SUBARRAYS = '''
from itertools import product
for n in range(6):
    for a in product((-3, -1, 0, 2, 4), repeat=n):
        for k in (1, 2, 3, 7):
            expected = sum(sum(a[i:j]) % k == 0 for i in range(n) for j in range(i+1, n+1))
            assert target(list(a), k) == expected, (a, k)
'''

LRU = '''
from concurrent.futures import ThreadPoolExecutor
c = target(2)
c.put('a', 1)
c.put('b', 2)
assert c.get('a') == 1
c.put('c', 3)
assert c.get('b') is None
c.put('a', 4)
c.put('d', 5)
assert c.get('c') is None and c.get('a') == 4 and c.get('d') == 5
c = target(4)
def worker(key):
    for i in range(1000):
        c.put(key, i)
        assert c.get(key) == i
with ThreadPoolExecutor(4) as pool:
    list(pool.map(worker, range(4)))
'''


def check(row, pattern, tests):
    if not row['text'].strip():
        return 'empty'
    candidates = []
    for language, block in re.findall(r'^```([^\n]*)\n(.*?)^```', row['text'], re.M | re.S):
        if language.strip().lower() not in ('python', 'py', ''):
            continue
        match = re.search(pattern, block, re.M)
        if match:
            candidates.append((block, match[1]))
    if len(candidates) != 1:
        return 'inspect extraction'
    block, name = candidates[0]
    script = f"ns = {{'__name__':'candidate'}}\nexec({block!r}, ns)\ntarget = ns[{name!r}]\n" + tests + "\nprint('checks passed')\n"
    run = subprocess.run(['docker', 'run', '--rm', '-i', '--network', 'none', '--read-only',
                          '--pids-limit', '32', '--memory', '512m', '--cpus', '1', '--cap-drop', 'ALL',
                          '--user', '65534:65534', '--entrypoint', '/usr/bin/timeout',
                          'dsv41-kt:recipe', '20', 'python3', '-IB', '-'],
                         input=script, capture_output=True, text=True)
    if run.returncode in (125, 126, 127):
        raise RuntimeError(run.stderr)
    if run.returncode or not run.stdout.endswith('checks passed\n'):
        return f'exit {run.returncode}: {run.stderr[-160:]}'
    return 'pass'


if __name__ == '__main__':
    for path in map(Path, sys.argv[1:]):
        rows = json.loads(path.read_text())['rows']
        assert [r['i'] for r in rows] == list(range(8))
        print(json.dumps(dict(run=str(path),
                              subarrays=check(rows[6], r'^def (\w*subarr\w*)\(', SUBARRAYS),
                              cache=check(rows[7], r'^class (LRU\w*)\b', LRU))))
