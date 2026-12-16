"""Exercise the E55f direct reader against independent unaligned preads."""
import ctypes as c
import os
import random
import tempfile
from pathlib import Path

read = c.CDLL(str(Path(__file__).with_name('direct.so'))).gather
read.argtypes = [c.c_int, c.c_long, c.c_long, c.c_long, c.c_void_p, c.c_long, c.c_void_p, c.c_void_p]
with tempfile.NamedTemporaryFile(dir=Path(__file__).parent) as f:
    size = 2053
    for start in (256, 257, 504, 505, 511, 664, 672):
        rnd = random.Random(start)
        scale = start + 256 * size + 7
        f.seek(0)
        f.write(rnd.randbytes(scale + 8 * size))
        f.truncate()
        f.flush()
        fd = os.open(f.name, os.O_RDONLY | os.O_DIRECT)
        try:
            for ids in ([], [0], [size-1, 1, 0, 0], rnd.choices(range(size), k=8192), [-1], [size]):
                n = len(ids)
                w, s = c.create_string_buffer(256*n), c.create_string_buffer(8*n)
                result = read(fd, start, scale, size, (c.c_long*n)(*ids), n, w, s)
                if ids in ([-1], [size]):
                    assert result < 0
                    continue
                assert result == 0, result
                for dst, base, width in ((w, start, 256), (s, scale, 8)):
                    assert dst.raw == b''.join(os.pread(f.fileno(), width, base + i*width) for i in ids)
            f.truncate(scale + 8*size - 1)
            assert read(fd, start, scale, size, (c.c_long*1)(size-1), 1, w, s) < 0
        finally:
            os.close(fd)
print('direct: exact bytes, valid partial EOF, rejected missing byte and out-of-range rows')
