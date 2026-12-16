import os
import tempfile
from pathlib import Path

from pack55f import pack

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / 'test'
    for count in (1, 15, 16, 62):
        w, s = os.urandom(count * 256), os.urandom(count * 8)
        p.write_bytes(b'x' * 664 + w + s)
        with p.open('rb') as f, (p.parent / 'packed').open('wb') as dst:
            pack(f, dst, count, 664, 664 + len(w), blocks=2)
        packed = (p.parent / 'packed').read_bytes()
        assert len(packed) == ((count + 14) // 15) * 4096
        for i in range(count):
            page, j = divmod(i, 15)
            a = 4096 * page + j * 256
            b = 4096 * page + 3840 + j * 8
            assert packed[a:a+256] == w[i*256:i*256+256]
            assert packed[b:b+8] == s[i*8:i*8+8]
    print('pack: exact full and partial pages, multiple blocks')
