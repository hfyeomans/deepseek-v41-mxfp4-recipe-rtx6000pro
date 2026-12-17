"""E59c: compare fixed-route CUDA callbacks and CPU batching, without the rest of the model."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch
from ownership import check_affinity, compare, inputs, load, tasks


def record(label, width, times, output, expected):
    parity = compare(output, expected)
    print(label, width, parity, [round(median(t), 3) for t in times], flush=True)
    row = dict(label=label, width=width, parity=parity, ms=times)
    ext, = {Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
            if '_kt_kernel_ext_avx512_bf16.' in line}
    row['extension'] = hashlib.sha256(ext.read_bytes()).hexdigest()
    Path(f'/out/{label}-{width}.json').write_text(json.dumps(row)+'\n')


def callbacks(layers, width, data, kernel_trial=None):
    # Reuse the same pinned addresses and native tasks across modes. The graph
    # holds a single step. Stage the next set of recorded inputs outside it.
    *source, expected = data
    host = [torch.empty_like(t[0], pin_memory=True) for t in source]
    gpu = [t.cuda() for t in host]
    result = torch.empty_like(host[0], device='cuda')
    out = torch.empty_like(host[0], pin_memory=True)
    bsz = torch.tensor([width], dtype=torch.int32, pin_memory=True)
    work = tasks(layers, bsz, *host, out)
    pool = layers[0].cpu_infer
    stream = torch.cuda.Stream()
    graphs = {}
    modes = ('plain',) if kernel_trial else ('plain', 'pair', 'skip')
    for mode in modes:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            handle = stream.cuda_stream
            for i, pair in enumerate(work):
                for dest, src in zip(host[:2], gpu[:2]):
                    dest[i].copy_(src[i], non_blocking=True)
                for j in range(len(pair)):
                    host[2][i, j].copy_(gpu[2][i, j], non_blocking=True)
                if mode == 'plain' or len(pair) == 1:
                    for job in pair:
                        pool.submit_with_cuda_stream(handle, job)
                else:
                    now, later = host[2][i]
                    pool.submit_decode_pair(handle, *pair, now.data_ptr(), later.data_ptr(),
                                            out[i].data_ptr(), out[i+1].data_ptr(), now.numel(),
                                            out[i].nbytes, i > 0, mode == 'skip')
                pool.sync_with_cuda_stream(handle, len(pair)-1)
                result[i].copy_(out[i], non_blocking=True)
        graphs[mode] = graph

    times = {mode: [] for mode in graphs}
    first = {}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    outputs = torch.empty_like(expected, device='cuda')
    for repeat in range(7):
        for mode in (graphs if repeat % 2 else reversed(graphs)):
            elapsed = []
            for n in range(len(expected)):
                for dest, src in zip(gpu, source):
                    dest.copy_(src[n])
                begin.record()
                graphs[mode].replay()
                end.record()
                end.synchronize()
                elapsed.append(begin.elapsed_time(end))
                outputs[n].copy_(result)
            got = outputs.cpu()
            assert torch.equal(got, expected), (mode, compare(got, expected))
            if repeat:
                times[mode].append(elapsed)
            else:
                first[mode] = got
    for mode in graphs:
        record(kernel_trial or mode, width, times[mode], first[mode], expected)


def batching(layers, data):
    # Give every candidate precomputed active rows and free output clearing.
    # Inactive rows in immediate jobs must still retain the previous deferred sum.
    x, wt, ids, expected = data
    out = torch.empty_like(x)
    one = torch.tensor([1], dtype=torch.int32)
    four = torch.tensor([4], dtype=torch.int32)
    pool = layers[0].cpu_infer
    plans = {mode: [] for mode in ('group', 'sparse', 'rows')}
    for n in range(len(x)):
        grouped = tasks(layers, four, x[n], wt[n], ids[n], out[n])
        for plan in plans.values():
            plan.append([])
        for i, pair in enumerate(grouped):
            jobs = {mode: [[], []] for mode in plans}
            for j, task in enumerate(pair):
                active = (ids[n, i, j] >= 0).any(1).nonzero().flatten().tolist()
                if not active:
                    continue
                rows = [layers[i].moe.forward_task(
                    one.data_ptr(), 6, ids[n, i, j, r].data_ptr(), wt[n, i, r].data_ptr(),
                    x[n, i, r].data_ptr(), out[n, i+j, r].data_ptr(), i > 0 and j == 0,
                ) for r in active]
                jobs['group'][j] = [task]
                jobs['sparse'][j] = rows if len(rows) == 1 else [task]
                jobs['rows'][j] = rows
            for mode, (now, later) in jobs.items():
                plans[mode][-1].append((now+later, len(later)))
    times = {mode: [] for mode in plans}
    first = {}
    for repeat in range(7):
        for mode in (plans if repeat % 2 else reversed(plans)):
            out.zero_()
            elapsed = []
            for step in plans[mode]:
                start = perf_counter_ns()
                for jobs, pending in step:
                    for job in jobs:
                        pool.submit(job)
                    pool.sync(pending)
                elapsed.append((perf_counter_ns()-start)/1e6)
            if repeat == 0:
                first[mode] = out.clone()
                print('batching', mode, compare(out, expected), flush=True)
                if mode == 'group':
                    assert torch.equal(out, expected)
            else:
                assert torch.equal(out, first[mode])
                times[mode].append(elapsed)
    for mode in plans:
        record(mode, 4, times[mode], first[mode], expected)


def verify_split(layers, width, data):
    # Independent control: same 165 experts and full IDs, only change where
    # partial results round to BF16. No second process or renumbered weights.
    x, wt, ids, expected = data
    bsz = torch.tensor([width], dtype=torch.int32)
    pool = layers[0].cpu_infer
    outputs = []
    for reject in (ids >= 83, ids < 83):
        masked = ids.masked_fill(reject, -1)
        out = torch.empty_like(x)
        for n in range(len(x)):
            for pair in tasks(layers, bsz, x[n], wt[n], masked[n], out[n]):
                for job in pair:
                    pool.submit(job)
                pool.sync(len(pair)-1)
        outputs.append(out)
    got = outputs[0] + outputs[1]
    stats = compare(got, expected)
    for trial in (1, 2):
        row = json.loads(Path(f'/out/split{trial}-{width}.json').read_text())
        assert stats['sha256'] == row['parity']['sha256']
    idx = (got.float()-expected.float()).abs().argmax()
    stats.update(at_max=[float(t.flatten()[idx]) for t in (expected, got, *outputs)])
    print('association', width, stats, flush=True)
    Path(f'/out/association-{width}.json').write_text(json.dumps(stats)+'\n')


if __name__ == '__main__':
    trial = sys.argv[1] if len(sys.argv) > 1 else None
    layers = load(0, 165, range(16))
    for width in (1, 4):
        data = inputs(width, 0, 165)
        if not trial:
            verify_split(layers, width, data)
        callbacks(layers, width, data, trial)
        if not trial and width == 4:
            batching(layers, data)
        check_affinity(range(16))
