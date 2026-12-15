"""E54: catch first-page-only advice, including when a neighbour masks the miss."""
import json
import os
import runpy
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.layers.engram import _FileTable

snapshot = Path(sys.argv[1])
index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
Hasher = runpy.run_path('scripts/engram-working-set.py')['Hasher']
misses = {'analysis': [], 'overlay': []}
checks = rows = 0


def check(table, offsets, ids, label):
    global checks
    checks += 1
    weights, scales = offsets
    analysis = SimpleNamespace(w_off=[weights], s_off=[scales], dim=256)
    local = torch.tensor(ids, dtype=torch.long)
    absolute = local + table.row_start
    want = sorted({(base + row * width + b) // 4096 for row in absolute.tolist()
                   for base, width in [(weights, 256), (scales, 8)] for b in range(width)})
    if Hasher.pages(analysis, 0, absolute).tolist() != want:
        misses['analysis'].append(label)
    if table._pages(local) != [p * 4096 for p in want]:
        misses['overlay'].append(label)


for layer in (1, 14):
    prefix = f'layers.{layer}.engram.embed.'
    with (snapshot / index[prefix + 'weight']).open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(n))
        offsets = [8 + n + header[prefix + field]['data_offsets'][0] for field in ('weight', 'scale')]
        count, dim = header[prefix + 'weight']['shape']
        assert dim == 256 and header[prefix + 'scale']['shape'] == [count, 8]
        for rank in range(2):
            start = count * rank // 2
            size = count * (rank + 1) // 2 - start
            table = _FileTable(str(snapshot), layer, start, size)
            for group in [[], *([i] for i in range(16)), [size - 1], [14, 0, 13, 13, size - 1]]:
                check(table, offsets, group, [layer, rank, group])
            ids = [*range(16), 13, size - 1, 0]
            local = torch.tensor(ids)
            table.submit(local)
            for tensor, off, width in zip(table.gather(local), offsets, (256, 8)):
                expected = b''.join(os.pread(f.fileno(), width, off + (start + i) * width) for i in ids)
                assert tensor.view(torch.uint8).numpy().tobytes() == expected
            rows += len(ids)

# Last byte at 4095 vs 4096 for each tensor, with the other in a separate page.
for w, s in [(3840, 12280), (3841, 12280), (3840, 12281)]:
    table.row_start, table.w_lo, table.s_lo = 0, w, s
    check(table, (w, s), [0], [w, s])
print(json.dumps(dict(cases=checks, byte_exact_rows=rows, mismatches=misses)))
assert not any(misses.values()), 'page coverage differs from byte enumeration'
