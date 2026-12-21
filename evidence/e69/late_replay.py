"""Replay the two Flash-1214 candidate selectors on SM120 without model files."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from b12x.attention.dsa_indexer import _mxfp4_preparation as prep, fused_indexer
from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
from b12x.preparation import PreparedCall


def prepare_selector(blocks, inputs):
    rows, width = inputs['candidate_indices'].shape
    device = inputs['candidate_indices'].device
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    compact = blocks == 2
    config = FusedMXFP4Config(
        ctas_per_row=blocks, grid_layout='row_major', mxfp4_aligned_q=True,
        mxfp4_threads=512 if compact else 1024, mxfp4_score_passes=2 if compact else 1,
        mxfp4_coop_residency=2 if compact else 1, mxfp4_compact_shared=compact,
        state_reset_pdl=blocks > 1, mxfp4_serial_state_words=8968 if compact else 2,
    )
    query = SimpleNamespace(max_candidates=width, max_q_rows=rows, num_q_heads=32,
                            max_page_table_width=8192, page_size=128,
                            operands={'persistent_merge_state': {}, 'index_k_cache': {'alignment': 16}})
    kwargs = prep.resolve_fused_mxfp4_kwargs(
        query, SimpleNamespace(mxfp4=config, fused_merge='auto'), device, sms=sms
    )
    kernel = fused_indexer.DSAFusedIndexerKernel(**kwargs)
    pack, state = kernel.merge_scratch_elements(rows)
    scratch = dict(pack_values=torch.empty(pack, device=device),
                   pack_indices=torch.empty(pack, dtype=torch.int32, device=device),
                   merge_state=torch.zeros(state, dtype=torch.int32, device=device))
    args = prep._ordinary_arguments(inputs, scratch, width, True)
    source = hashlib.sha256(Path(fused_indexer.__file__).read_bytes()).hexdigest()
    spec = prep.KernelCompileSpec.from_key('e69.late', 1, (kwargs, rows, source))
    program = prep.b12x_compile(kernel, *args, compile_spec=spec)
    fused_indexer._check_mxfp4_cooperative_residency(kernel, program, num_rows=rows, num_sms=sms)
    return PreparedCall(run=lambda: prep.run_compiled(program, (*args[:-2], prep.current_cuda_stream(), args[-1])),
                        owners=(inputs, scratch))


def replay(blocks):
    rows = 512 if blocks == 1 else 128
    device = torch.device('cuda:0')
    width = 16384
    lengths = torch.zeros(rows, dtype=torch.int32, device=device)
    ids = torch.empty((rows, 512), dtype=torch.int32, device=device)
    scores = torch.empty_like(ids, dtype=torch.float32)
    candidates = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    pages = torch.full((1, 8192), -1, dtype=torch.int32, device=device)
    pages[0, :128] = torch.arange(128, device=device)
    pool = torch.full((128, 8704), 127, dtype=torch.uint8, device=device)
    inputs = dict(
        q_mxfp4=torch.full((rows, 32, 64), 0x22, dtype=torch.uint8, device=device),
        q_scales=torch.full((rows, 32, 4), 127, dtype=torch.uint8, device=device),
        query_weights=torch.ones((rows, 32), dtype=torch.bfloat16, device=device),
        index_k_cache=pool, page_table=pages, cache_lengths=lengths,
        active_width=torch.zeros(1, dtype=torch.int32, device=device),
        candidate_indices=candidates, candidate_lengths=torch.empty_like(lengths),
        output_indices=ids, output_scores=scores,
    )
    selector = prepare_selector(blocks, inputs)

    # The export autotuner keeps the entire candidate list for a short cache.
    # A block can see nothing except masked positions (all logical ID -1).
    keys = pool[:, :8192].view(128, 128, 64)
    keys.fill_(0x22)
    candidates[:] = torch.arange(width, device=device)
    inputs['active_width'].fill_(width)
    inputs['candidate_lengths'].fill_(width)
    lengths.fill_(512)
    selector.run()
    assert (ids.cpu().numpy() == np.arange(512)).all() and (scores.cpu().numpy() == 4096).all()
    if blocks == 4:
        return 0

    # Each unit key scores 32 × 128. Give the last slot to the first zero
    # in logical order, even if the incoming list or physical thread order changes.
    rng = np.random.default_rng(69)
    errors = 0
    for n, tied in [(513, 2), (894, 383), (895, 384), (896, 385),
                    (1024, 1024), (2048, 2048), (4096, 4096), (16384, 16384)]:
        keys.fill_(0x22)
        zero = np.sort(rng.choice(n, tied, replace=False))
        keys[zero // 128, zero % 128] = 0
        reference = np.full(n, 4096, dtype=np.float32)
        reference[zero] = 0
        expected = np.sort(np.argsort(-reference, kind='stable')[:512])
        lengths.fill_(n)
        inputs['candidate_lengths'].fill_(n)
        inputs['active_width'].fill_(n)
        misses = 0
        for _ in range(8):
            candidates[:, :n] = torch.as_tensor(rng.permutation(n), dtype=torch.int32, device=device)
            ids.fill_(-1)
            scores.fill_(-torch.inf)
            selector.run()
            idx, values = ids.cpu().numpy(), scores.cpu().numpy()
            assert (idx >= 0).all() and (idx < n).all() and (np.diff(idx, axis=1) > 0).all()
            assert np.array_equal(values, reference[idx])
            assert np.all(np.sort(values, axis=1) == np.sort(reference[expected]))
            misses += int(np.any(idx != expected, axis=1).sum())
        print(json.dumps(dict(blocks=blocks, candidates=n, tied=tied, observations=8 * rows,
                              not_lowest=misses)))
        errors += misses
    return errors


if __name__ == '__main__':
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    failures = sum(replay(blocks) for blocks in (4, 1, 2))
    assert failures == 0, f'{failures} selections broke logical tie order'
