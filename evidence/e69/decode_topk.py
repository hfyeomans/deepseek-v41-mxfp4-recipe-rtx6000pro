"""Check ordered SM120 decode selection at the three sync478 widths, without weights."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from b12x.attention.dsa_indexer import _mxfp4_preparation as prep, fused_indexer
from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config


def compile_selector(inputs, page_size):
    rows = len(inputs['cache_lengths'])
    candidates = inputs['candidate_indices'] is not None
    compact = rows == 4 and not candidates
    batched = rows > 1 and not candidates
    config = FusedMXFP4Config(
        ctas_per_row=32 if candidates else 94 if batched else 171,
        tile_schedule='contiguous' if batched else 'cyclic', grid_layout='row_major',
        mxfp4_aligned_q=True, state_reset_pdl=batched, mxfp4_compact_shared=compact,
        mxfp4_threads=512 if compact else 1024, mxfp4_score_passes=2 if compact else 1,
        mxfp4_coop_residency=2 if compact else 1,
    )
    query = SimpleNamespace(max_candidates=16384 if candidates else 0, max_q_rows=rows,
                            num_q_heads=32, max_page_table_width=8192, page_size=page_size,
                            operands={'index_k_cache': {'alignment': 16}})
    device = inputs['cache_lengths'].device
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    kwargs = prep.resolve_fused_mxfp4_kwargs(
        query, SimpleNamespace(mxfp4=config, fused_merge='auto'), device, sms=sms
    )
    kernel = fused_indexer.DSAFusedIndexerKernel(**kwargs)
    assert kernel.coop_merge_possible and not kernel.self_reset
    pack, words = kernel.merge_scratch_elements(rows)
    scratch = dict(pack_values=torch.empty(pack, device=device),
                   pack_indices=torch.empty(pack, device=device, dtype=torch.int32),
                   merge_state=torch.empty(words, device=device, dtype=torch.int32))
    args = prep._ordinary_arguments(inputs, scratch, kernel.score_width, True)
    source = hashlib.sha256(Path(fused_indexer.__file__).read_bytes()).hexdigest()
    spec = prep.KernelCompileSpec.from_key('e69.decode_topk', 1, (kwargs, rows, source))
    program = prep.b12x_compile(kernel, *args, compile_spec=spec)
    fused_indexer._check_mxfp4_cooperative_residency(kernel, program, num_rows=rows, num_sms=sms)

    def launch():
        # The graph resets only 520 words per row. Poison all other scratch words.
        state = scratch['merge_state'].view(rows, 8968)
        state.fill_(909)
        state[:, :256].zero_()
        state[:, 4352:4608].zero_()
        state[:, 8960:].zero_()
        prep.run_compiled(program, (*args[:-2], prep.current_cuda_stream(), args[-1]))

    return launch


def fixtures(candidates, rng):
    # Unit queries, unit scales. Each packed E2M1 byte holds two 0s, 1s or 2s.
    # The 2,970-key case has the captured cutoff counts, not the captured scores.
    for n, above, tied in [(511, 0, 511), (513, 511, 2), (2970, 487, 27),
                           (2970, 512, 0), (131072, 0, 131072), (131072, 511, 640)]:
        positions = np.arange(n, dtype=np.int32)
        if candidates and n > 16384:
            # Many more live keys than candidates. The smallest ID has larger low
            # 16 bits than the IDs in the second half of the candidate list.
            positions = positions[57344:73728]
        level = np.zeros(n, dtype=np.uint8)
        order = rng.permutation(positions)
        level[order[:above]] = 2
        level[order[above:above + tied]] = 1
        scores = level.astype(np.float32) * 4096
        winners = positions[np.argsort(-scores[positions], kind='stable')[:512]]
        yield level, positions, np.sort(winners), scores


def replay(rows, candidates):
    rng = np.random.default_rng(6903)
    tests = list(fixtures(candidates, rng))
    page = 128 if candidates else 64
    pages = 131072 // page
    device = torch.device('cuda:0')
    lengths = torch.empty(rows, dtype=torch.int32, device=device)
    pool = torch.full((rows * pages, page * 68), 127, dtype=torch.uint8, device=device)
    table = torch.full((rows, 8192), -1, dtype=torch.int32, device=device)
    ids = torch.empty((rows, 512), dtype=torch.int32, device=device)
    values = torch.empty_like(ids, dtype=torch.float32)
    inputs = dict(
        q_mxfp4=torch.full((rows, 32, 64), 0x22, device=device, dtype=torch.uint8),
        q_scales=torch.full((rows, 32, 4), 127, device=device, dtype=torch.uint8),
        query_weights=torch.ones((rows, 32), device=device, dtype=torch.bfloat16),
        cache_lengths=lengths, index_k_cache=pool, page_table=table,
        active_width=torch.empty(1, device=device, dtype=torch.int32),
        candidate_indices=torch.full((rows, 16384), -1, dtype=torch.int32, device=device) if candidates else None,
        candidate_lengths=torch.empty_like(lengths) if candidates else None,
        output_indices=ids, output_scores=values,
    )
    launch = compile_selector(inputs, page)
    misses = [0] * len(tests)
    for start in range(len(tests)):
        batch = [(start + row) % len(tests) for row in range(rows)]
        for row, case in enumerate(batch):
            level, positions, _, _ = tests[case]
            lengths[row] = len(level)
            physical = rng.permutation(pages).astype(np.int32) + row * pages
            table[row, :pages] = torch.as_tensor(physical, device=device)
            keys = np.pad(level, (0, -len(level) % page)).reshape(-1, page)
            pool[physical[:len(keys)], :page * 64] = torch.as_tensor(
                keys * 0x22, device=device
            ).repeat_interleave(64, dim=1)
            if candidates:
                inputs['candidate_lengths'][row] = len(positions)
                inputs['candidate_indices'][row, :len(positions)] = torch.as_tensor(
                    rng.permutation(positions), device=device
                )
        inputs['active_width'].copy_(lengths.max())
        for _ in range(32):
            ids.fill_(-2)
            values.fill_(torch.nan)
            launch()
            selected, actual = ids.cpu().numpy(), values.cpu().numpy()
            for row, case in enumerate(batch):
                _, _, expected, scores = tests[case]
                ix = selected[row, :len(expected)]
                assert ix.min() >= 0 and ix.max() < len(scores) and (np.diff(ix) > 0).all()
                assert np.array_equal(actual[row, :len(expected)], scores[ix])
                assert np.array_equal(np.sort(scores[ix]), np.sort(scores[expected]))
                misses[case] += int(not np.array_equal(ix, expected))
    print(json.dumps(dict(rows=rows, candidates=candidates, checks=32 * rows * len(tests),
                          wrong_ids=misses)), flush=True)
    return sum(misses)


if __name__ == '__main__':
    assert __debug__ and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    failures = sum(replay(rows, candidates) for candidates in (False, True) for rows in (1, 2, 4))
    assert not failures, f'{failures} selections broke logical tie order'
