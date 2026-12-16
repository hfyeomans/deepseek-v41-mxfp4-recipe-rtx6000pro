#!/usr/bin/env python3
"""Build or audit the optional Flash-1214 Engram cache without modifying Hub files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

SNAPSHOT = '8108c1f477ea07125394e8be834696f6f9b13cfe'
SHARDS = {
    1: ('model-00047-of-00048.safetensors', 'd2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf'),
    14: ('model-00048-of-00048.safetensors', '56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead'),
}
LAYOUT = '15x256+15x8/4096-v1'


def identity(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns]


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return sha.hexdigest()


def layout(snapshot, layer, name):
    if snapshot.name != SNAPSHOT:
        raise ValueError('packed Engram requires the pinned Flash-1214 snapshot')
    index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
    key = f'layers.{layer}.engram.embed.'
    with (snapshot / name).open('rb') as src:
        size, = struct.unpack('<Q', src.read(8))
        header = json.loads(src.read(size))
    rows = header[key + 'weight']['shape'][0]
    offsets = []
    for field, dtype, width in [('weight', 'F8_E4M3', 256), ('scale', 'F8_E8M0', 8)]:
        entry = header[key + field]
        lo, hi = entry['data_offsets']
        if (index[key + field] != name or entry['dtype'] != dtype or
                entry['shape'] != [rows, width] or hi - lo != rows * width):
            raise ValueError(f'unexpected Engram layout in {name}')
        offsets.append(8 + size + lo)
    return rows, *offsets


def pack(src, dst, rows, weight, scale):
    sha = hashlib.sha256()
    # 64 MiB output blocks. Pad only the last page; never spill a row across pages.
    for start in range(0, rows, 16384 * 15):
        n = min(rows - start, 16384 * 15)
        count = (n + 14) // 15
        src.seek(weight + start * 256)
        weights = src.read(n * 256)
        src.seek(scale + start * 8)
        scales = src.read(n * 8)
        if len(weights) != n * 256 or len(scales) != n * 8:
            raise ValueError('short Engram source read')
        pages = bytearray(count * 4096)
        for i in range(count):
            base = i * 4096
            pages[base:base+3840] = weights[i*3840:(i+1)*3840].ljust(3840, b'\0')
            pages[base+3840:base+3960] = scales[i*120:(i+1)*120].ljust(120, b'\0')
        sha.update(pages)
        dst.write(pages)
    dst.flush()
    os.fsync(dst.fileno())
    os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return sha.hexdigest()


def check(snapshot, output, *, deep=False):
    """Fast launch guard for a private local cache. A full audit also rereads all bytes."""
    if snapshot.name != SNAPSHOT:
        raise ValueError('packed Engram requires the pinned Flash-1214 snapshot')
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['layout'] != LAYOUT or manifest['snapshot'] != SNAPSHOT:
        raise ValueError('wrong Engram cache version or checkpoint')
    for layer, (name, sha) in SHARDS.items():
        source, packed = snapshot / name, output / (name + '.packed')
        row = manifest['files'][name]
        rows, _, _ = layout(snapshot, layer, name)
        if (row['source'] != identity(source) or row['source_sha256'] != sha or packed.is_symlink()
                or row['packed'] != identity(packed) or row['packed'][2] != (rows + 14) // 15 * 4096):
            raise ValueError(f'stale or modified Engram cache or source: {name}')
        if deep and (digest(source) != sha or digest(packed) != row['packed_sha256']):
            raise ValueError(f'Engram checksum mismatch: {name}')


def build(snapshot, output):
    if output.exists():
        raise FileExistsError(f'choose a new directory, refusing to replace {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.engram-') as tmp:
        root = Path(tmp)

        def write(layer):
            name, expected = SHARDS[layer]
            src, dst = snapshot / name, root / (name + '.packed')
            original = identity(src)
            if digest(src) != expected:
                raise ValueError(f'wrong source SHA-256: {name}')
            print('verified source', name, flush=True)
            with src.open('rb') as f, dst.open('xb') as g:
                sha = pack(f, g, *layout(snapshot, layer, name))
            dst.chmod(0o444)
            saved = identity(dst)
            if digest(dst) != sha:
                raise ValueError(f'Engram readback failed: {name}')
            print('verified packed', name, sha, flush=True)
            return name, dict(source=original, source_sha256=expected, packed=saved, packed_sha256=sha)

        with ThreadPoolExecutor(2) as workers:
            files = dict(workers.map(write, SHARDS))
        with (root / 'manifest.json').open('x') as f:
            json.dump(dict(snapshot=SNAPSHOT, layout=LAYOUT, files=files), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        check(snapshot, root)
        root.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--snapshot', type=Path, default=Path.home() /
                        '.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots' / SNAPSHOT)
    args = parser.parse_args()
    if args.action == 'build':
        build(args.snapshot, args.output)
    else:
        check(args.snapshot, args.output, deep=True)
    print('verified', args.output)
