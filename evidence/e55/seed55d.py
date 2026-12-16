"""Build one byte per page for the prompt bodies used by prefill55.py, offline."""
from pathlib import Path
import random
import runpy
import sys

import numpy as np

snapshot = Path(sys.argv[1])
h = runpy.run_path('scripts/engram-working-set.py')['Hasher'](snapshot)
bench = runpy.run_path('scripts/bench-prefill.py')
text = runpy.run_path('scripts/bench-engram-warmth.py')['RealText'](
    [Path(p) for p in ('docs/LEARNING.md', 'docs/BENCHMARKS.md', 'scripts/serve_config.py',
                       'scripts/serve-hybrid.sh', 'scripts/release-smoke.sh', 'README.md')])
assert len(set(h.shards)) == len(h.shards) == 2
maps = [np.zeros(((snapshot / name).stat().st_size + 4095)//4096, dtype=np.uint8) for name in h.shards]
for i in range(3):
    for n in (16384, 32768):
        for prompt in (bench['make_prompt'](n, random.Random(777 + 1000*n + i)), text.take(n)):
            ids = h.ids(prompt)
            for layer, mask in enumerate(maps):
                mask[h.pages(layer, ids[:, layer, :].reshape(-1)).numpy()] = 1
for name, mask in zip(h.shards, maps):
    mask.tofile(Path('/out') / (name + '.mask'))
    print(name, int(mask.sum()))
