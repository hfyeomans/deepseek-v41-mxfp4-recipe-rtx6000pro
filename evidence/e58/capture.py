"""Exercise stable slot addresses, graph replay and deferred kt reads around one swap."""
import torch
from scripts.tests.test_kt_deferral_adjacency import compact_selector


class Capture:
    num_experts = 165

    def __init__(self, rank, batch, resident, pool, moe, fused, table):
        self.rank = rank
        self.pool = pool
        self.moe = moe
        self.fused = fused
        self.resident = resident
        self.table = table
        # Move each direction through both the protected and deferred slots.
        self.ids = torch.tensor([[0, 220, 1, 2, 221, 222], [219, 220, 1, 2, 221, 222],
                                 [1, 220, 0, 2, 221, 222], [1, 220, 219, 2, 221, 222]], device='cuda')
        self.x = torch.randn(batch, 5120, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(batch)).cuda()
        self.weights = torch.tensor([[.35, .25, .16, .12, .08, .04]], device='cuda').repeat(batch, 1)
        self.bs = torch.tensor([batch], dtype=torch.int32)
        self.host_x = self.x.cpu().pin_memory()
        self.host_weights = self.weights.cpu().pin_memory()
        self.host_ids = [torch.empty((batch, 6), dtype=torch.long, pin_memory=True) for _ in range(2)]
        self.outputs = [torch.empty_like(self.host_x, pin_memory=True) for _ in range(2)]
        self.follow = torch.tensor([[2, 3, -1, -1, -1, -1]]).repeat(batch, 1).pin_memory()
        self.graphs = []
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for row in self.ids:
                ids = row.repeat(batch, 1)
                self.run(ids)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                out = self.run(ids)
                graph.capture_end()
                self.graphs.append((graph, ids, out))

    def task(self, ids, out, incremental=False):
        return self.moe.forward_task(self.bs.data_ptr(), 6, ids.data_ptr(), self.host_weights.data_ptr(),
                                     self.host_x.data_ptr(), out.data_ptr(), incremental)

    def run(self, ids):
        physical = self.table[ids]
        gpu = physical.masked_fill(physical >= 219, -1)
        if self.rank == 0:
            cpu = (physical.long()-219).clamp_min(-1)
            # K=6, D=4. The next task adds its immediate output into the
            # deferred slot, as in kt submit_forward.
            now, later = self.host_ids
            immediate, deferred = compact_selector()(self, cpu, self.weights, 2)
            now.copy_(immediate, non_blocking=True)
            later.copy_(deferred, non_blocking=True)
            stream = torch.cuda.current_stream().cuda_stream
            self.pool.submit_with_cuda_stream(stream, self.task(now, self.outputs[0]))
            self.pool.submit_with_cuda_stream(stream, self.task(later, self.outputs[1]))
        output = self.fused(self.x, gpu, self.weights, *self.resident, 10., 2, self.rank)
        if self.rank == 0:
            self.pool.sync_with_cuda_stream(stream, 1)
            self.pool.submit_with_cuda_stream(stream, self.task(self.follow, self.outputs[1], True))
            self.pool.sync_with_cuda_stream(stream, 0)
        return output

    def check(self, swapped, reference, demoted=219):
        for graph, ids, output in self.graphs:
            graph.replay()
            torch.cuda.synchronize()
            expected = ids.clone()
            if swapped:
                expected[ids == 0] = demoted
                expected[ids == 219] = 0
            gpu = expected.masked_fill(expected >= 219, -1)
            ref = self.fused(self.x, gpu, self.weights, *reference, 10., 2, self.rank)
            assert torch.equal(output, ref) and torch.isfinite(output).all(), ('GPU replay', self.rank, ids)
            if self.rank == 0:
                cpu = (expected.cpu()-219).clamp_min(-1)
                for i, actual in enumerate(self.outputs):
                    single = cpu.clone()
                    if i:
                        single[:, :2] = -1
                    else:
                        single[:, 2:] = -1
                    assert torch.equal(self.host_ids[i], single)
                    ref_cpu = torch.empty_like(actual)
                    self.pool.submit(self.task(single, ref_cpu))
                    if i:
                        self.pool.submit(self.task(self.follow, ref_cpu, True))
                    self.pool.sync()
                    assert torch.equal(actual, ref_cpu) and torch.isfinite(actual).all(), ('kt replay', i, ids)
