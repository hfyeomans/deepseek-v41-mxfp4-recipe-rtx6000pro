"""Check scale lock extent, weight-only advice and unchanged byte order on 1214."""
import json
import os
import struct
import sys
from pathlib import Path

import torch
from sglang.srt.layers.engram import _FileTable

snapshot = Path(sys.argv[1])
index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']

def locked():
    return int(Path('/proc/self/status').read_text().split('VmLck:')[1].split()[0]) * 1024

tables = []
for layer in (1, 14):
    prefix = f'layers.{layer}.engram.embed.'
    with (snapshot / index[prefix + 'weight']).open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(n))
        w, s = [8 + n + header[prefix + field]['data_offsets'][0] for field in ('weight', 'scale')]
        rows, dim = header[prefix + 'weight']['shape']
        assert dim == 256 and header[prefix + 'scale']['shape'] == [rows, 8]
        for rank in range(2):
            start = rows * rank // 2
            size = rows * (rank + 1) // 2 - start
            before = locked()
            table = _FileTable(str(snapshot), layer, start, size)
            tables.append(table)
            expected = ((s + 8 * (start + size) + 4095) // 4096 - (s + 8 * start) // 4096) * 4096
            assert locked() - before == expected, (locked() - before, expected)
            for ids in [[], *([i] for i in range(16)), [size - 1, 0, 13, 13, 14, size // 2]]:
                local = torch.tensor(ids, dtype=torch.long)
                pages = {(w + (start + i) * 256 + b) // 4096 * 4096 for i in ids for b in range(256)}
                assert table._pages(local) == sorted(pages)
                table.submit(local)
                for tensor, off, width in zip(table.gather(local), (w, s), (256, 8)):
                    want = b''.join(os.pread(f.fileno(), width, off + (start + i) * width) for i in ids)
                    assert tensor.view(torch.uint8).numpy().tobytes() == want
            print(layer, rank, expected, 'locked, 18 groups exact', flush=True)
print('total locked', locked())
