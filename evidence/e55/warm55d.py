"""Seed or count only the pages named by seed55d.py. Run from the host."""
import ctypes as ct
import hashlib
import json
import mmap
from pathlib import Path
import sys

snapshot, masks, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
assert mmap.PAGESIZE == 4096 and phase in ('seed', 'ready', 'prime', 'end')
libc = ct.CDLL(None, use_errno=True)
paths = sorted(masks.glob('*.safetensors.mask'))
assert len(paths) == 2
results = []
for path in paths:
    mask = path.read_bytes()
    shard = snapshot / path.stem
    with shard.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        assert len(mask) == (len(mm) + 4095)//4096
        if phase == 'seed':
            mm.madvise(mmap.MADV_RANDOM)
            start = 0
            while (p := mask.find(b'\1', start)) >= 0:
                start = mask.find(b'\0', p)
                if start < 0:
                    start = len(mask)
                mm.madvise(mmap.MADV_WILLNEED, p*4096, min(len(mm), start*4096)-p*4096)
            # WILLNEED is advisory. Fault the requested pages in before measuring.
            p = mask.find(b'\1')
            while p >= 0:
                mm[p*4096]
                p = mask.find(b'\1', p+1)
        vec = bytearray(len(mask))
        addr = ct.addressof(ct.c_char.from_buffer(mm))
        if libc.mincore(ct.c_void_p(addr), ct.c_size_t(len(mm)), (ct.c_char * len(vec)).from_buffer(vec)):
            raise OSError(ct.get_errno(), 'mincore')
        matched = (int.from_bytes(mask, 'little') & int.from_bytes(vec, 'little')).bit_count()
        target = mask.count(1)
        assert target and (phase != 'seed' or matched == target), (matched, target)
        results.append(dict(shard=shard.name, sha256=hashlib.sha256(mask).hexdigest(),
                            target=target, matched=matched, resident=vec.count(1)))
print(json.dumps(dict(phase=phase, shards=results)))
