"""Exercise the SM120 512-position selector on one GPU with no checkpoint."""
import json
from types import SimpleNamespace

import torch
from b12x.attention.dsa_indexer import _mxfp4_preparation as prep, mxfp4


def run(rows, partitions):
    heads, width = 32, 524288
    query = SimpleNamespace(num_q_heads=heads, page_size=64, max_q_rows=rows,
                            max_candidates=0, max_page_table_width=width // 64)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    kernel, merge = prep._compile_multiquery_dense(
        query, 11 if partitions == 1 else 10, partitions, {'effective_sms': sms},
        specialize_pool_vec_aligned=True,
    )
    assert (merge is None) == (partitions == 1)

    # Unit E2M1 entries (0x2) and E8M0 scales (127). Only two keys score zero.
    pool = torch.full((9, 4352), 127, dtype=torch.uint8, device='cuda')
    keys = pool[:, :4096].view(9, 64, 64)
    keys.fill_(0x22)
    for pos in (13, 448):
        keys[pos // 64, pos % 64].zero_()
    lengths = torch.tensor([512, 513, 514, 513], device='cuda', dtype=torch.int32).repeat(rows // 4)
    pages = torch.full((1, width // 64), -1, dtype=torch.int32, device='cuda')
    pages[0, :9] = torch.arange(9, device='cuda')
    ids = torch.empty((rows, 512), device='cuda', dtype=torch.int32)
    scores = torch.empty_like(ids, dtype=torch.float32)
    inputs = dict(
        q_mxfp4=torch.full((rows, heads, 64), 0x22, device='cuda', dtype=torch.uint8),
        q_scales=torch.full((rows, heads, 4), 127, device='cuda', dtype=torch.uint8),
        query_weights=torch.ones((rows, heads), device='cuda', dtype=torch.bfloat16),
        index_k_cache=pool, page_table=pages, cache_lengths=lengths,
        active_width=torch.tensor([514], device='cuda', dtype=torch.int32),
        output_indices=ids, output_scores=scores,
    )
    scratch = {name: torch.empty(shape, device='cuda', dtype=dtype)
               for name, (dtype, shape) in mxfp4.multiquery_scratch_shapes(rows, partitions).items()
               if name != 'selected_values'}
    args, merge_args = prep._multiquery_dense_arguments(inputs, scratch, width, partitions)
    if merge is not None:
        # Freeze the partial lists so only the final merge can change the winning ID.
        prep.run_compiled(kernel, (*args, prep.current_cuda_stream()))
        counts = scratch['partial_counts']
        assert (counts[:, 0] >> 16 == 2).all()
        assert ((counts[:, 0] & 65535) + counts[:, 1] == lengths).all()
        kernel, args = merge, merge_args
    choices = []
    for _ in range(20):
        prep.run_compiled(kernel, (*args, prep.current_cuda_stream()))
        tied = (ids == 13) | (ids == 448)
        assert (ids[:, 0] >= 0).all() and (ids[:, -1] < lengths).all()
        assert (ids[:, 1:] > ids[:, :-1]).all()
        assert (tied.sum(1) == 514 - lengths).all()
        assert (scores[tied] == 0).all() and (scores[~tied] == heads * 128).all()
        choices.append((ids == 13).any(1))
    selected = torch.stack(choices)
    for n in (512, 513, 514):
        group = selected[:, lengths == n]
        print(json.dumps(dict(test='synthetic', sms=sms, partitions=partitions, visible=n, launches=len(group),
                              rows=group.shape[1], kept_13=int(group.sum()),
                              varied=int((group != group[0]).any(0).sum()))))
    if merge is not None:
        check_merge(merge, merge_args, scratch, ids, scores)
    # At 513 there is room for exactly one zero. The diagnostic prefers ID 13.
    return int((~selected[:, lengths == 513]).sum())


def check_merge(merge, args, scratch, ids, scores):
    # Inject partial lists directly. The second partition starts above 65,535
    # but has smaller low bits than the first. Only one tied ID can survive.
    positions = scratch['partial_indices']
    values = scratch['partial_values'].view(torch.bfloat16)
    counts = scratch['partial_counts']
    capacity = positions.shape[1]
    offsets = torch.arange(capacity) * 65024 + 4096
    logical = offsets[:, None] + torch.arange(512)
    gpu_ids = logical.cuda()
    rng = torch.Generator(device='cuda').manual_seed(69)
    for parts, ties in [(2, 511), (2, 512), (2, 513), (8, 3585)]:
        if parts > capacity:
            continue
        # The eight-way case fills the 2,048-slot buffer before the best
        # scores arrive. The first tied position must survive both trims.
        counts.fill_(512)
        counts[:, 0] += parts << 16
        weights = torch.zeros_like(logical, dtype=torch.bfloat16)
        weights[0 if parts == 2 else 7, :511] = 1
        if parts == 2:
            weights[1, ties - 1:] = -1
        # The input is in logical order before shuffling. A stable CPU sort
        # therefore breaks equal scores by the original, full-width ID.
        selected = weights[:parts].flatten().argsort(descending=True, stable=True)[:512].sort().values
        expected = logical.flatten()[selected].cuda()
        expected_scores = weights.flatten()[selected].cuda()
        gpu_weights = weights.cuda()
        for _ in range(4):
            order = torch.rand(positions.shape, device='cuda', generator=rng).argsort(-1)
            positions.copy_(gpu_ids.expand_as(positions).gather(2, order))
            values.copy_(gpu_weights.expand_as(values).gather(2, order))
            prep.run_compiled(merge, (*args, prep.current_cuda_stream()))
            assert (ids == expected).all() and (scores == expected_scores).all()
        print(json.dumps(dict(test='merge_boundary', capacity=capacity, partitions=parts,
                              ties=ties, rows=len(ids), launches=4)))


if __name__ == '__main__':
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    failures = run(2048, 1) + run(512, 8) + run(1024, 2)
    assert failures == 0, f'{failures} selections did not prefer the smaller logical ID'
