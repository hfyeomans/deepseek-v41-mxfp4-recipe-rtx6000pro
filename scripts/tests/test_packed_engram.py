#!/usr/bin/env python3
"""Small real shard pair: reject wrong bytes and never publish one layer alone."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packed_engram as pe


class PackedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / 'packed'
        self.snap = Path(tmp.name) / pe.SNAPSHOT
        self.snap.mkdir()
        self.shards = {}
        self.expected = {}
        index = {}
        for layer, n in [(1, 15), (14, 31)]:
            name = f'layer-{layer}.safetensors'
            prefix = f'layers.{layer}.engram.embed.'
            header = {
                prefix + 'weight': dict(dtype='F8_E4M3', shape=[n, 256], data_offsets=[0, n*256]),
                prefix + 'scale': dict(dtype='F8_E8M0', shape=[n, 8], data_offsets=[n*256, n*264]),
            }
            index.update(dict.fromkeys(header, name))
            encoded = json.dumps(header).encode()
            w = [bytes([layer + i])*256 for i in range(n)]
            s = [bytes([200 - i])*8 for i in range(n)]
            data = struct.pack('<Q', len(encoded)) + encoded + b''.join(w + s)
            (self.snap / name).write_bytes(data)
            self.shards[layer] = (name, hashlib.sha256(data).hexdigest())
            self.expected[name] = b''.join(b''.join(w[i:i+15]).ljust(3840, b'\0') +
                                          b''.join(s[i:i+15]).ljust(256, b'\0') for i in range(0, n, 15))
        (self.snap / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
        old = pe.SHARDS
        self.addCleanup(setattr, pe, 'SHARDS', old)
        pe.SHARDS = self.shards

    def test_bytes_and_immutable_publication(self):
        pe.build(self.snap, self.output)
        pe.check(self.snap, self.output, deep=True)
        for name, expected in self.expected.items():
            self.assertEqual((self.output / (name + '.packed')).read_bytes(), expected)
        with self.assertRaises(FileExistsError):
            pe.build(self.snap, self.output)

    def test_missing_or_modified_files(self):
        with self.assertRaises(FileNotFoundError):
            pe.check(self.snap, self.output)
        pe.build(self.snap, self.output)
        path = self.output / 'layer-14.safetensors.packed'
        before = path.stat()
        self.assertEqual(before.st_mode & 0o222, 0)
        path.chmod(0o644)
        with path.open('r+b') as f:
            f.seek(4000)
            f.write(b'X')
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaises(ValueError):
            pe.check(self.snap, self.output)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            pe.check(self.snap, self.output)

    def test_failed_second_shard_leaves_no_cache(self):
        src = self.snap / self.shards[14][0]
        src.write_bytes(src.read_bytes()[:-1] + b'X')
        with self.assertRaises(ValueError):
            pe.build(self.snap, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.iterdir()), [self.snap])

    def test_interruption_before_publish(self):
        with patch.object(Path, 'rename', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            pe.build(self.snap, self.output)
        self.assertEqual(list(self.output.parent.iterdir()), [self.snap])

    def test_audit_detects_corruption_even_with_updated_metadata(self):
        pe.build(self.snap, self.output)
        name = self.shards[14][0]
        path = self.output / (name + '.packed')
        path.chmod(0o644)
        path.write_bytes(bytes(path.stat().st_size))
        manifest = self.output / 'manifest.json'
        data = json.loads(manifest.read_text())
        data['files'][name]['packed'] = pe.identity(path)
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            pe.check(self.snap, self.output, deep=True)

    def test_replaced_source_or_snapshot(self):
        pe.build(self.snap, self.output)
        with self.assertRaises(ValueError):
            pe.check(self.snap.parent / 'other', self.output)
        src = self.snap / self.shards[1][0]
        src.write_bytes(src.read_bytes()[:-1] + b'X')
        with self.assertRaises(ValueError):
            pe.check(self.snap, self.output)


if __name__ == '__main__':
    unittest.main()
