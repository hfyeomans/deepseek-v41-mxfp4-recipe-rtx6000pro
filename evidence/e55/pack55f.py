"""E55f scratch representation: fifteen complete rows per physical page."""
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np


def pack(src, dst, rows, weight, scale, blocks=16384):
    for i in range(0, rows, blocks * 15):
        n = min(rows - i, blocks * 15)
        pages = np.zeros(((n + 14) // 15, 4096), dtype=np.uint8)
        for offset, start, width in ((weight, 0, 256), (scale, 3840, 8)):
            src.seek(offset + i * width)
            data = np.fromfile(src, np.uint8, n * width).reshape(n, width)
            full, tail = divmod(n, 15)
            pages[:full, start:start + width * 15] = data[:full * 15].reshape(full, 15 * width)
            if tail:
                pages[-1, start:start + tail * width] = data[-tail:].ravel()
        pages.tofile(dst)
        if (i // (blocks * 15)) % 32 == 31:
            os.fdatasync(dst.fileno())
            os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


if __name__ == '__main__':
    snapshot, output = map(Path, sys.argv[1:])
    assert snapshot.name == '8108c1f477ea07125394e8be834696f6f9b13cfe'
    index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
    for layer in (1, 14):
        start = time.monotonic()
        key = f'layers.{layer}.engram.embed.'
        shard = index[key + 'weight']
        assert index[key + 'scale'] == shard
        path = output / (shard + '.packed')
        with (snapshot / shard).open('rb') as src, path.open('xb') as dst:
            size, = struct.unpack('<Q', src.read(8))
            header = json.loads(src.read(size))
            w, s = (header[key + k] for k in ('weight', 'scale'))
            rows, dim = w['shape']
            assert dim == 256 and s['shape'] == [rows, 8]
            pack(src, dst, rows, *(8 + size + x['data_offsets'][0] for x in (w, s)))
            os.fdatasync(dst.fileno())
            assert path.stat().st_size == (rows + 14) // 15 * 4096
            os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        print(shard, rows, path.stat().st_size, time.monotonic() - start, flush=True)
