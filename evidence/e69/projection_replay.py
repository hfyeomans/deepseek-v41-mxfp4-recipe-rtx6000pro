"""Check B12X prefill projections when identical rows move between graphs. One SM120, no weights."""
import json

import torch
from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
from b12x._lib.dense_gemm.preparation import (
    _lower_dense_gemm, _materialize_dense, resolve_prefill_128x256_flags,
)
from b12x.gemm._shared.wo_mxfp8 import (
    pack_fp8_block_scaled_weight_mxfp8, pack_mxfp8_scales_for_dense_gemm,
)
from engram_replay import measure


def capture(lhs, rhs, variant, *, preserve_raster=None):
    m, k, _ = lhs[0].shape
    n = rhs[0].shape[0]
    out = torch.empty((m, n, 1), device='cuda', dtype=torch.bfloat16)
    sk = variant == 'streamk'
    wide = variant != 'tile128'
    plan = _lower_dense_gemm(
        lhs, rhs, out, ab_dtype='float8_e4m3fn', sf_dtype='float8_e8m0fnu',
        c_dtype='bfloat16', sf_vec_size=32, expected_m=m,
        mma_tiler_mn=(128, 256 if wide else 128), _tile_k_override=64,
        _split_k_slices_override=1, _prefill_atom_241_override=True if wide else None,
        _preserve_raster_override=preserve_raster,
        _prefill_streamk_override=sk if wide else None)
    use_sk, _ = resolve_prefill_128x256_flags(plan)
    workspace = None
    if use_sk:
        size = streamk_required_bytes(m, n, 1, k, plan.sm_count)
        workspace = torch.empty(size, device='cuda', dtype=torch.uint8)
    state = _materialize_dense(plan, out.device)
    state.run(lhs, rhs, out, split_k_workspace=workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        state.run(lhs, rhs, out, split_k_workspace=workspace)
    # Keep the compiled kernel and its scratch live through all replays.
    return graph, out, workspace, state


def screen(name, k, n, seed):
    rng = torch.Generator().manual_seed(seed)

    def values(rows):
        return torch.randn((rows, k), generator=rng).cuda().to(torch.float8_e4m3fn)

    def scales(rows):
        return torch.randint(119, 130, (rows, k // 32), generator=rng, dtype=torch.uint8).cuda()

    weights = pack_fp8_block_scaled_weight_mxfp8(values(n), scales(n // 32), m=n, k=k, block_size=(32, 32))
    rhs = weights.values.view(n, k, 1), weights.scale_mma
    x, sf = values(509), scales(509)
    baseline = {}
    for m, offset in ((512, 0), (1536, 0), (1920, 137)):
        live = slice(offset, offset + len(x))
        rows, s = values(m), scales(m)
        rows[live].copy_(x)
        s[live].copy_(sf)
        lhs = rows.view(m, k, 1), pack_mxfp8_scales_for_dense_gemm(s, m=m, k=k)
        calls = {v: capture(lhs, rhs, v) for v in ('dp', 'streamk', 'tile128')}
        outputs, times = {}, {v: [] for v in calls}
        for v in [*calls, *reversed(calls)]:
            graph, out, *_ = calls[v]
            out.fill_(torch.nan)
            graph.replay()
            result = out[live].clone()
            assert result.isfinite().all() and result.any()
            assert torch.equal(result, outputs.setdefault(v, result))
            times[v].append(measure(graph))
            assert torch.equal(result, out[live])
        if m == 512:
            baseline = outputs
        drift = {v: int((x != baseline[v]).sum()) for v, x in outputs.items()}
        misses = {v: int((x != baseline['dp']).sum()) for v, x in outputs.items()}
        assert misses['dp'] == misses['tile128'] == 0
        print(json.dumps(dict(projection=name, seed=seed, rows=m, offset=offset, elements=baseline['dp'].numel(),
                              streamk_active=calls['streamk'][2] is not None, vs_dp512=misses,
                              vs_own512=drift, median_us=times)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in (6906, 6907):
            screen('q_b', 1280, 12288, seed)
            screen('wo_b', 3072, 5120, seed)
