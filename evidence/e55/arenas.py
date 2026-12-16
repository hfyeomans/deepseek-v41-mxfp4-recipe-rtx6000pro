"""Count resident pages once per shared kt CPU-expert arena, without faulting them in."""
import ctypes as ct
import json
import mmap
import os
import re
import time
from pathlib import Path

def resident(fd):
    length = os.fstat(fd).st_size
    count = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    flags = bytearray(count)
    with mmap.mmap(fd, length, access=mmap.ACCESS_COPY) as mm:
        addr = ct.addressof(ct.c_char.from_buffer(mm))
        if ct.CDLL(None, use_errno=True).mincore(ct.c_void_p(addr), ct.c_size_t(length), (ct.c_char * count).from_buffer(flags)):
            raise OSError(ct.get_errno(), 'mincore')
    return count, flags.count(1)

if __name__ == '__main__':
    layers = {}
    for proc in Path('/proc').glob('[0-9]*'):
        if not (proc / 'comm').read_text().startswith('sglang::schedul'):
            continue
        for path in (proc / 'fd').iterdir():
            try:
                name = os.readlink(path)
            except FileNotFoundError:
                continue
            match = re.match(r'/memfd:kt_arena_L(\d+) ', name)
            if not match or match[1] in layers:
                continue
            with path.open('rb') as f:
                layers[match[1]] = resident(f.fileno())
    assert layers, 'no shared kt weight mappings found'
    total, present = map(sum, zip(*layers.values()))
    print(json.dumps(dict(ns=time.time_ns(), layers=len(layers), pages=total, resident=present, page_size=mmap.PAGESIZE)))
    assert present == total, 'CPU expert pages missing'
