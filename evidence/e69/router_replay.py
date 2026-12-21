"""Compare the Flash-1214 prefill router on identical rows. Called by layer0_replay.py."""
import json

import torch
import triton
import triton.language as tl
from b12x.moe._shared.routing import route_topk

from engram_replay import measure


@triton.jit
def _gate_pairs(x, gate, parts, rows: tl.constexpr, cols: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    j = tl.program_id(1) * tile + tl.arange(0, tile)
    lane = tl.program_id(2)
    # Ten independent 512-wide dot products, only five partials in global memory.
    pair = tl.full((128, tile), 0., tl.float32)
    for half in tl.static_range(2):
        k = lane * 1024 + half * 512 + tl.arange(0, 64)
        acc = tl.full((128, tile), 0., tl.float32)
        for t in range(0, 512, 64):
            a = tl.load(x + i[:, None] * 5120 + k[None, :] + t)
            b = tl.load(gate + j[:, None] * 5120 + k[None, :] + t)
            acc = tl.dot(a, tl.trans(b), acc)
        pair += acc
    tl.store(parts + lane * rows * cols + i[:, None] * cols + j[None, :], pair)


@triton.jit
def _finish_gate(parts, out, size: tl.constexpr, alpha: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    total = tl.load(parts + i)
    for k in tl.static_range(1, 5):
        total += tl.load(parts + k * size + i)
    tl.store(out + i, total * alpha)


def project(inputs, weight, logits, parts, alpha=1.):
    if parts is None:
        if alpha == 1.:
            torch.mm(inputs, weight.T, out_dtype=logits.dtype, out=logits)
        else:
            torch.addmm(logits, inputs, weight.T, beta=0, alpha=alpha, out=logits)
        return
    rows, cols = len(inputs), len(weight)
    assert rows % 128 == 0 and inputs.shape == (rows, 5120) and weight.shape == (cols, 5120)
    assert cols in (32, 384, 512) and logits.shape == (rows, cols) and parts.shape == (5, rows, cols)
    assert all(t.is_contiguous() for t in (inputs, weight, parts, logits))
    tile = min(cols, 64)
    _gate_pairs[rows // 128, cols // tile, 5](inputs, weight, parts, rows, cols, tile, num_warps=4, num_stages=3)
    _finish_gate[logits.numel() // 512,](parts, logits, logits.numel(), alpha)


def center(bias):
    # A common shift cancels in ranking. The uncorrected scores still determine the weights.
    shift = bias.median()
    centered = bias - shift
    assert torch.equal(centered.double() + shift.double(), bias.double())
    return centered


def select(logits, bias, live):
    ids = torch.empty((len(logits), 6), dtype=torch.int32, device=logits.device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    route_topk(logits, torch.empty_like(weights), ids, weights, renormalize=True, score_func='sqrtsoftplus',
               correction_bias=bias, routed_scaling_factor=1.5)
    data = dict(logits=logits[live].cpu(), ids=ids[live].cpu(), weights=weights[live].cpu())
    assert all(x.isfinite().all() for x in data.values())
    assert torch.allclose(data['weights'].sum(1), torch.full((len(data['ids']),), 1.5))
    return data


def compare_routes(case, layer, x, expected):
    weight, bias = layer['ffn.gate.weight'], layer['ffn.gate.bias']
    assert weight.shape == (384, 5120) and weight.is_contiguous()
    assert x.shape == (509, 5120) and x.dtype == weight.dtype == torch.bfloat16
    reference = x.cpu().double() @ weight.cpu().double().T
    centered = center(bias)
    base = {}
    for rows, offset in ((512, 0), (1536, 0), (1920, 137)):
        live = slice(offset, offset + len(x))
        inputs = torch.zeros((rows, 5120), device=x.device, dtype=x.dtype)
        inputs[live].copy_(x)
        logits = torch.empty((rows, 384), device=x.device)
        parts = torch.empty((5, rows, 384), device=x.device)

        graphs = {}
        for name, scratch in (('stock', None), ('pairs', parts)):
            project(inputs, weight, logits, scratch)
            graphs[name] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[name], stream=torch.cuda.current_stream()):
                project(inputs, weight, logits, scratch)
        outputs = {}
        times = {k: [] for k in graphs}
        for name in [*graphs, *reversed(graphs)]:
            logits.fill_(torch.nan)
            parts.fill_(torch.nan)
            graphs[name].replay()
            for label, correction in ((name, bias),) if name == 'stock' else ((name, bias), ('centered', centered)):
                data = select(logits, correction, live)
                original = outputs.setdefault(label, data)
                assert all(torch.equal(data[k], original[k]) for k in data)
            if case == '04-benchmarks':
                times[name].append(measure(graphs[name]))
        same = (outputs['pairs']['ids'] == outputs['centered']['ids']).all(1)
        assert torch.equal(outputs['pairs']['weights'][same], outputs['centered']['weights'][same])
        for name, data in outputs.items():
            first = base.setdefault(name, data)
            diff = {k: int((t != first[k]).sum()) for k, t in data.items()}
            misses = (data['ids'].sort(dim=1).values != expected).any(1).nonzero().flatten().tolist()
            error = (data['logits'] - reference).abs()
            print(json.dumps(dict(case=case, policy=name, rows=rows, offset=offset, vs_512=diff,
                                  max_weight_delta=float((data['weights'] - first['weights']).abs().max()),
                                  vs_fp64_sets=misses, mean_abs=float(error.mean()), max_abs=float(error.max()),
                                  projection_us=times.get(name, []))), flush=True)
            if name != 'stock':
                assert not any(diff.values())
            if name == 'centered':
                assert not misses, (case, rows, misses)
