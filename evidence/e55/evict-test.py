"""Run inside the CPU-only recipe container, using two mappings per shard."""
import mmap
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from sglang.srt.managers.scheduler import Scheduler
from arenas import resident

with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    files = [Path(tmp) / str(i) for i in range(3)]
    for f in files:
        f.write_bytes(b'a' * (128 * mmap.PAGESIZE))
    fds = [os.open(f, os.O_RDWR) for f in files]
    for fd in fds:
        os.fsync(fd)
    workers = []
    for _ in range(2):
        scheduler = MagicMock(draft_worker=None)
        layers = []
        for f, fd in zip(files[:2], fds):
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            assert mm[::mmap.PAGESIZE] == b'a' * 128
            tbl = NS(mm=mm, path=str(f), _pending=None, _ahead_chunk=None, row_cache=MagicMock())
            layers.append(NS(embed=NS(file_table=tbl)))
        scheduler.tp_worker.model_runner.model.model.engram_ahead_layers = layers
        workers.append(scheduler)
    def evict():
        for fd in fds[:2]:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return [resident(fd)[1] for fd in fds]
    marker = Path('/tmp/e55-reset')
    for s in workers:
        assert Scheduler.flush_cache(s, empty_cache=False)
    assert evict() == [128, 128, 128]
    marker.write_text('reset')
    workers[0].is_fully_idle.return_value = False
    assert not Scheduler.flush_cache(workers[0], empty_cache=False)
    workers[0].is_fully_idle.return_value = True
    for i, s in enumerate(workers):
        assert Scheduler.flush_cache(s, empty_cache=False)
        counts = evict()
        print('after rank', i, counts, flush=True)
        assert counts == ([128, 128, 128] if i == 0 else [0, 0, 128])
    for s in workers:
        for layer in s.tp_worker.model_runner.model.model.engram_ahead_layers:
            table = layer.embed.file_table
            table.row_cache.tags.fill_.assert_called_once_with(-1)
            assert table.mm[::mmap.PAGESIZE] == b'a' * 128
    marker.write_text('evict')
    for s in workers:
        assert Scheduler.flush_cache(s, empty_cache=False)
        for layer in s.tp_worker.model_runner.model.model.engram_ahead_layers:
            layer.embed.file_table.row_cache.tags.fill_.assert_called_once_with(-1)
    assert evict() == [0, 0, 128]
    print('idle only, other file preserved, refault exact, row cache retained for edited prompts')
