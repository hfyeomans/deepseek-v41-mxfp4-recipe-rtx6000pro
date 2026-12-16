"""E55d: observe actual file advice. A mixed shard must keep its Engram pages."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from sglang.srt.model_loader.weight_utils import buffered_multi_thread_safetensors_weights_iterator

with tempfile.TemporaryDirectory() as d:
    files = [str(Path(d) / f'{i}.safetensors') for i in range(3)]
    names = [['layers.0.mlp.weight'], ['layers.1.engram.embed.weight', 'layers.1.mlp.weight'],
             ['layers.14.engram.embed.scale']]
    expected = {}
    for i, (path, keys) in enumerate(zip(files, names)):
        tensors = {k: torch.arange(128) + i for k in keys}
        expected.update(tensors)
        save_file(tensors, path)
    advice = []
    original = os.posix_fadvise

    def observe(fd, offset, size, mode):
        if mode == os.POSIX_FADV_DONTNEED:
            advice.append(os.readlink(f'/proc/self/fd/{fd}'))
        return original(fd, offset, size, mode)

    with patch.object(os, 'posix_fadvise', observe):
        actual = dict(buffered_multi_thread_safetensors_weights_iterator(files, max_workers=2))
    assert actual.keys() == expected.keys() and all(torch.equal(actual[k], v) for k, v in expected.items())
    assert advice == files[:1], advice
    print('Only ordinary weights received DONTNEED; all tensors match')
