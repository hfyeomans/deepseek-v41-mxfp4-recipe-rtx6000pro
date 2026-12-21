"""Replay the three-part Engram sum on one GPU, without model weights or a server."""
import hashlib
import json
import statistics

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _sum_three(a, b, c, out, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + i, i < size, other=0.).to(tl.float32)
    y = tl.load(b + i, i < size, other=0.).to(tl.float32)
    z = tl.load(c + i, i < size, other=0.).to(tl.float32)
    tl.store(out + i, (x + y) + z, i < size)


def inputs(rows, seed):
    # Every summand and their exact integer sum fit in BF16 and FP32 respectively.
    rng = np.random.default_rng(seed)
    units = rng.integers(-255, 256, size=(3, rows, 25600), dtype=np.int32)
    units <<= rng.integers(0, 13, size=units.shape, dtype=np.int32)
    units[:, 0, :2] = [[256, 256], [1, 1], [-256, 1]]
    parts = torch.from_numpy(units).float().div_(256).bfloat16()
    reference = torch.from_numpy(units.sum(0, dtype=np.int32)).float().div_(256).bfloat16()
    assert reference[0, :2].tolist() == [1 / 256, 1 + 1 / 128]
    return parts, reference


def capture(parts, mode):
    assert parts.is_contiguous() and parts.dtype == torch.bfloat16
    a, b, c = parts.unbind()
    tmp = None if mode == 'fused' else torch.empty_like(a, dtype=a.dtype if mode == 'bf16' else torch.float32)
    result = torch.empty_like(a)

    def add():
        if mode == 'fused':
            _sum_three[(triton.cdiv(a.numel(), 1024),)](a, b, c, result, a.numel(), 1024)
            return
        if mode == 'promote':
            tmp.copy_(a).add_(b)
        else:
            torch.add(a, b, out=tmp)
        torch.add(tmp, c, out=result)

    for _ in range(3):
        add()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        add()
    return graph, tmp, result


def measure(graph):
    samples = []
    for _ in range(21):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 50)
    return round(statistics.median(samples), 3)


def screen(rows):
    seeds = [6903, 6904]
    parts, ref = inputs(rows, seeds[0])
    device = parts.cuda()
    graphs = {mode: capture(device, mode) for mode in ('bf16', 'storage', 'promote', 'fused')}
    errors, hashes = [], []
    for seed in seeds:
        if seed != seeds[0]:
            parts, ref = inputs(rows, seed)
            device.copy_(parts)
        hashes.append(hashlib.sha256(parts.view(torch.int16).numpy().tobytes()).hexdigest())
        errors.append({})
        for mode, (graph, _, result) in graphs.items():
            graph.replay()
            errors[-1][mode] = int((result.cpu() != ref).sum())
        assert errors[-1]['bf16'] >= 2 and errors[-1]['promote'] == errors[-1]['fused'] == 0
    timings = {mode: [] for mode in graphs}
    for mode in [*graphs, *reversed(graphs)]:
        timings[mode].append(measure(graphs[mode][0]))
    print(json.dumps(dict(test='engram_add', torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name(),
                          rows=rows, width=ref.size(1), seeds=seeds, bf16_sha256=hashes, mismatches=errors,
                          median_us=timings), separators=(',', ':')))


if __name__ == '__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (128, 256, 512):
            screen(n)
