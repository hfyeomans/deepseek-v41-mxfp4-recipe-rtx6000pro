"""Check V4.1 pair-state ownership on compact verify, without loading model weights."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def check(lengths):
    slots = torch.tensor([5, 2, 7, 1], dtype=torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32)
    starts = lens.cumsum(0) - lens
    prefix = torch.tensor([8, 9, 7, 4], dtype=torch.int32)
    n = sum(lengths)
    expected = torch.repeat_interleave(slots.long(), lens)
    positions = torch.cat([torch.arange(i, i + j) for i, j in zip(prefix, lengths)])
    layout = SimpleNamespace(qo_indptr_device=torch.cat([starts, lens.sum()[None]]))
    batch = SimpleNamespace(
        req_pool_indices=slots,
        forward_mode=ForwardMode.TARGET_VERIFY,
        encoder_swa_replay=False,
        spec_info=SimpleNamespace(draft_token_num=6, ragged_verify_layout=layout),
    )
    raw = backend.DSV4RawVerifyMetadata(
        slots,
        prefix,
        torch.arange(1, n + 1),
        extend_seq_lens=lens,
        extend_start_loc=starts,
        verify_lens=lens,
        total_verify_tokens=n,
    )
    # Stub unrelated cache allocation and attention, preserving the metadata flow
    # into the compressor. The GPU serve checks the expansion kernel itself.
    obj = SimpleNamespace(
        speculative_num_draft_tokens=6,
        has_c4=False,
        has_c128=False,
        MAX_SEQ_LEN_FOR_CAPTURE=65536,
        req_to_token=None,
        token_to_kv_pool=None,
        _expand_prefill_casually_vectorized=lambda **kw: (
            positions.int() + 1,
            expected.int(),
        ),
        make_core_attn_metadata=lambda **kw: SimpleNamespace(
            low_ratios=(1, 2), positions_casual=kw["seq_lens_casual"] - 1
        ),
        init_forward_metadata_indexer=lambda *a, **kw: None,
    )
    obj.forward_metadata = (
        backend.DeepseekV4AttnBackend.make_forward_metadata_from_raw_verify(obj, raw)
    )
    seen = []
    obj._low_ratio_compress = lambda layer, x, req, pos, batch: seen.append((req, pos))
    with patch.object(backend, "dsa_use_prefill_cp", return_value=False):
        backend.DeepseekV4AttnBackend.forward_low_ratio_sources(
            obj,
            layer=SimpleNamespace(compressor=True),
            x=None,
            q_lora=None,
            positions=positions,
            forward_batch=batch,
            run_indexer=False,
        )
    req, pos = seen[0]
    torch.testing.assert_close(req, expected)
    torch.testing.assert_close(pos, positions)
    print("compact compressor owners and positions match", lengths)


for lengths in ([6, 1, 5, 6], [1, 6, 6, 5], [6, 6, 6, 6]):
    check(lengths)
