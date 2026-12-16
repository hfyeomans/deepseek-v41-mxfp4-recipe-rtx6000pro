"""Real shard checks before each E55f screen. Run in recipe container."""
import json
import os
import struct
import sys
from pathlib import Path

import torch
from sglang.srt.layers.engram import _FileTable

snapshot = Path(sys.argv[1])
index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
for layer in (1, 14):
    prefix = f'layers.{layer}.engram.embed.'
    with (snapshot / index[prefix + 'weight']).open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(n))
        offsets = [8 + n + header[prefix + field]['data_offsets'][0] for field in ('weight', 'scale')]
        count, dim = header[prefix + 'weight']['shape']
        for rank in range(2):
            start = count * rank // 2
            size = count * (rank + 1) // 2 - start
            table = _FileTable(str(snapshot), layer, start, size)
            if hasattr(table, 'packed_dir'):
                assert table.packed_dir == os.environ.get('SGLANG_DSV41_ENGRAM_PACKED_DIR', '')
                arm = 'packed' if table.packed_dir else 'mmap'
            else:
                arm = table.arm
            assert arm in ('mmap', 'packed', 'direct', 'stage')
            torch.manual_seed(layer + rank)
            ids = torch.cat([torch.arange(31), torch.randint(size, (8192,)), torch.tensor([0, 0, size-1])])
            def check(local):
                w, s = table.gather(local)
                for tensor, off, width in zip((w, s), offsets, (256, 8)):
                    expected = b''.join(os.pread(f.fileno(), width, off + (start + i)*width) for i in local.tolist())
                    assert tensor.view(torch.uint8).numpy().tobytes() == expected
                if arm == 'stage':
                    table.copied(w)
                return w.data_ptr()
            table.submit(ids)
            table.submit(ids.flip(0), chunk_ahead=True)
            a = check(ids)
            table.submit(ids[:24])
            check(ids[:24])
            table.submit(ids.flip(0)[:4096])
            b = check(ids.flip(0)[:4096])
            table.submit(ids)
            table.submit(ids[1:])
            check(ids[2:])
            assert table.stats['chunk_hit'] == table.stats['ahead_dropped'] == table.stats['ahead_miss'] == 1
            if arm == 'stage':
                assert a != b and len(table.slots) == 2 and all(not slot['busy'] for slot in table.slots)
            print(arm, layer, rank, 'exact', flush=True)
