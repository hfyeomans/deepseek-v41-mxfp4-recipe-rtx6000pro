"""Replay the 128-row prefill router against the wider path. One SM120, no checkpoint."""
import json

import torch
from b12x.moe._shared import routing

from engram_replay import measure


def capture(rows, *, warp=False):
    logits = torch.empty((rows, 384), device='cuda')
    correction = torch.zeros(384, device='cuda')
    valid = torch.zeros(1, device='cuda', dtype=torch.int32)
    ids = torch.empty((rows, 6), device='cuda', dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    selected = torch.empty_like(weights)
    launcher = None
    if warp:
        compiled = routing._compile_cute_route_topk(
            torch.cuda.current_device(), is_bf16=False, score_func='sqrtsoftplus', renormalize=True,
            has_correction_bias=True, has_image_bias=False, has_valid_tokens=True)
        launcher = routing._CuteRouteTopKLauncher(compiled, is_bf16=False)

    def call():
        routing.route_topk(logits, selected, ids, weights, renormalize=True, score_func='sqrtsoftplus',
                           correction_bias=correction, routed_scaling_factor=1.5, num_valid_tokens=valid,
                           _launcher=launcher)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call()

    def replay(x, bias):
        n = len(x)
        logits.fill_(torch.nan)[:n].copy_(x)
        correction.copy_(bias)
        valid.fill_(n)
        ids.fill_(-2)
        selected.fill_(torch.nan)
        weights.fill_(torch.nan)
        graph.replay()
        assert (ids[n:] == -1).all() and (weights[n:] == 0).all() and (selected[n:] == 0).all()
        return [t[:n].cpu() for t in (selected, ids, weights)]

    return graph, replay


def screen():
    wide = capture(512)
    small = {'default': capture(128), 'warp': capture(128, warp=True)}
    for seed in (6908, 6909):
        rng = torch.Generator().manual_seed(seed)
        for n in (0, 1, 127, 128):
            x = torch.randn((n, 384), generator=rng)
            x[:1].zero_()  # Exact tie: larger expert IDs win.
            bias = torch.zeros(384)
            ref = wide[1](x, bias)
            expected = x.double().argsort(dim=1, stable=True)[:, -6:].flip(1)
            assert torch.equal(ref[1], expected)
            assert torch.equal(ref[0], x.gather(1, expected))
            scores = torch.logaddexp(ref[0].double(), torch.tensor(0.)).sqrt()
            torch.testing.assert_close(ref[2].double(), 1.5 * scores / scores.sum(1, keepdim=True),
                                       rtol=1e-6, atol=0.)
            for method, (_, replay) in small.items():
                out = replay(x, bias)
                diff = [int((a != b).sum()) for a, b in zip(out, ref)]
                print(json.dumps(dict(seed=seed, valid=n, method=method, diff=diff)), flush=True)
                assert not any(diff[:2])
                if method == 'warp':
                    assert not diff[2]
                elif n > 1:
                    assert diff[2] > 0, 'the stock paths no longer disagree'
    for method in [*small, *reversed(small)]:
        print(json.dumps(dict(method=method, rows=128, median_us=measure(small[method][0]))), flush=True)


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        screen()
