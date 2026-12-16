"""E55c: distinguish a fresh admission from the already prepared E53 fixture."""
from array import array
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import torch
from sglang.srt.layers.engram import _FileTable
from sglang.srt.managers import scheduler
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

names = ['layers.1.engram.embed.' + s for s in ('weight', 'scale')]
header = json.dumps({
    names[0]: dict(dtype='F8_E4M3', shape=[32, 256], data_offsets=[0, 8192]),
    names[1]: dict(dtype='F8_E8M0', shape=[32, 8], data_offsets=[8192, 8448]),
}).encode().ljust(320)
Path('/tmp/model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(names, 't.bin')}))
Path('/tmp/t.bin').write_bytes(struct.pack('<Q', len(header)) + header + bytes(i % 251 for i in range(8448)))
scheduler.get_schedule = lambda: NS(chunked_prefill_size=3)
observed = []
for wrapped, prepared in ((False, True), (False, False), (True, True), (True, False)):
    for flag in (0, 1):
        os.environ['SGLANG_DSV41_ENGRAM_ADMISSION_PREFETCH'] = str(flag)
        table = _FileTable('/tmp', 1, 0, 32)
        hasher = NS(history=torch.zeros(1), max_ngram_size=4, hash_chunk=lambda x: x.tokens[:, None, None])
        model = NS(engram_hasher=hasher, engram_ahead_layers=[NS(embed=NS(file_table=table), layer_hash_index=0)])
        runner = NS(model=NS(model=model) if wrapped else model)
        req = Req('e55c', '', array('q', [7, 15, 29, 30]), SamplingParams())
        if prepared:
            req._refresh_fill_ids()
        before = list(req.full_untruncated_fill_ids)
        scheduler.Scheduler._engram_admission_prefetch(NS(tp_worker=NS(model_runner=runner)), req)
        assert list(req.full_untruncated_fill_ids) == before
        ids = torch.tensor([7, 15, 29])
        if table._admission is not None:
            assert torch.equal(table._admission[0], ids)
        table.submit(ids)
        for got, source in zip(table.gather(ids), (table.weight, table.scale)):
            assert torch.equal(got.view(torch.uint8), source.view(torch.uint8)[ids])
        observed.append(table.stats['adm_hit'])
    print('wrapped', wrapped, 'prepared', prepared, 'hits off/on', observed[-2:])
assert observed == [0, 1] * 4, observed
