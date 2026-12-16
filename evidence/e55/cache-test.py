"""E55: enforce a host-wide TP2 budget and exact gathers under slot collisions."""
import json
import os
import struct
from pathlib import Path

import torch
from sglang.srt.layers.engram import _FileTable

rows = 32768
os.environ['SGLANG_DSV41_ENGRAM_ROW_CACHE_MB'] = '1'
index = {}
for layer in (1, 14):
    w, s = [f'layers.{layer}.engram.embed.{field}' for field in ('weight', 'scale')]
    index[w] = index[s] = f'{layer}.bin'
    header = json.dumps({
        w: dict(dtype='F8_E4M3', shape=[rows, 256], data_offsets=[0, rows * 256]),
        s: dict(dtype='F8_E8M0', shape=[rows, 8], data_offsets=[rows * 256, rows * 264]),
    }).encode().ljust(656)
    with open('/tmp/' + index[w], 'wb') as f:
        f.write(struct.pack('<Q', len(header)) + header)
        f.write((bytes(range(251)) * (rows * 264 // 251 + 1))[:rows * 264])
Path('/tmp/model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
tables = [_FileTable('/tmp', layer, rank * (rows // 2), rows // 2) for layer in (1, 14) for rank in range(2)]
allocated = sum(t.nbytes for table in tables for t in (table.row_cache.tags, table.row_cache.w, table.row_cache.s))
print('capacity bytes including tags', allocated, flush=True)
assert 2**20 - 4*272 < allocated <= 2**20, allocated
for table in tables:
    c = table.row_cache.capacity
    def check(ids):
        local = torch.tensor(ids, dtype=torch.long)
        table.submit(local)
        w, s = table.gather(local)
        assert torch.equal(w.view(torch.uint8), table.weight.view(torch.uint8)[local])
        assert torch.equal(s.view(torch.uint8), table.scale.view(torch.uint8)[local])
    check([13, 13+c, 13+c, 13+2*c, 13, 13+3*c])
    check([13+3*c, 13+c, 13+3*c])
    assert table.stats['cache_hit'] == 2, table.stats
    check([13+c])
    assert table.stats['cache_hit'] == 3, table.stats
    check(list(range(c * 12)))
    check(list(range(c * 11, c * 12)))
    assert table.stats['cache_hit'] == 4 + c, table.stats
print('four rank/layer shards: duplicate, eviction, mixed-hit and refill checks passed')
