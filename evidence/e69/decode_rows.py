"""TP3 kernel check: run each checkpoint layer independently on seeded rows.

Usage: python decode_rows.py SNAPSHOT [LAYER ...] in the E69 export environment.
No server, saved activations, Engram files, or output from another layer needed.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from b12x.moe._shared.kernels import w4a8_persistent_layer as kernel
from b12x.preparation import load_programs
from cuda.bindings import runtime
from safetensors import safe_open

from expert_replay import load
from layer0_replay import pack


RANKS = range(3)
H = 5120
BF = torch.bfloat16
U8 = torch.uint8
SPEC = dict(intermediate=768, oa=3072, max_rows=8, csf_inline=True, world_size=3, inbox_max_rows=96)
REPEATS = 8
# Row index, or None for a hole. The count excludes trailing padding, not holes.
MIXED = [([1, 0], 2), ([0, 1, 2, 3], 1), ([2, 0, 1, 3], 3), ([3, None, 1, 0], 4),
         ([3, 2, 1, 0], 4), ([7, 6, None, 3, 0, 4, 2, 1], 5),
         ([0, 1, 2, 3, 4, 5, 6, 7], 8), ([4, 1, 1, 0, 7, 6, 0, 2], 8)]


def weights(snapshot, layer, rank):
    scratch = tuple(torch.empty(shape, dtype=U8, device=rank) for shape in [(384, 160, 1536), (384, 24, H)])
    (up, down), experts = load(snapshot, rank, layer, scale_scratch=scratch)
    rp = experts._impl.representation.value
    csf = experts._impl.nvfp4_csf
    assert rp.weight_pack == 'standard' and csf is not None
    result = dict(w13_rp=rp.w13_rp, w2_rp=rp.w2_rp, w13_sfb=csf.first.scales.storage.view(U8),
                  w2_sfb=csf.second.scales.storage.view(U8), sh_gu_vals=up[0].view(U8).reshape(-1, H),
                  sh_gu_scale_mma=up[1].view(U8), sh_dn_vals=down[0].view(U8).reshape(H, -1),
                  sh_dn_scale_mma=down[1].view(U8))
    with safe_open(snapshot / f'model-{layer+3:05}-of-00048.safetensors', framework='pt') as f:
        def get(name):
            return f.get_tensor(f'layers.{layer}.{name}')

        def shard(name, dim, width, fill):
            x = get(name)
            # Eight attention groups, padded to three groups per rank.
            chunk = x.split(width, dim)[rank]
            shape = list(chunk.shape)
            shape[dim] = width
            out = torch.full(shape, fill, dtype=U8)
            out.narrow(dim, 0, chunk.size(dim)).copy_(chunk.view(U8))
            return out.view(x.dtype).cuda()

        for name, dim in [('wo_a', 0), ('wo_b', 1)]:
            w = shard(f'attn.{name}.weight', dim, 3072, 0)
            values, scales = pack(w, shard(f'attn.{name}.scale', dim, 96, 127))
            result[name + '_vals'] = values.view(U8).reshape(w.shape)
            result[name + '_scale_mma'] = scales
        result.update(w_router=get('ffn.gate.weight').cuda(), correction_bias=get('ffn.gate.bias').cuda(),
                      ffn_norm=get('ffn_norm.weight').cuda(), fn=get('hc_ffn_fn').cuda(),
                      hc_scale=get('hc_ffn_scale').cuda(), hc_base=get('hc_ffn_base').cuda())
    if layer not in (0, 13, 39):
        with safe_open(snapshot / f'model-{layer+4:05}-of-00048.safetensors', framework='pt') as f:
            result['pm_next_norm'] = f.get_tensor(f'layers.{layer+1}.attn_norm.weight').cuda()
    return result


def check(snapshot, layer, devices):
    seed = 6925 + layer
    gen = torch.Generator().manual_seed(seed)
    angle = torch.randn(8, 32, generator=gen)
    rows = dict(resid0=torch.randn(8, 4, H, generator=gen).to(BF),
                attn_post=torch.rand(8, 4, generator=gen), attn_comb=torch.eye(4).repeat(8, 1, 1).flatten(1),
                attn_pre=torch.rand(8, 4, generator=gen).softmax(1), cos_sin=torch.cat([angle.cos(), angle.sin()], 1))
    attention = torch.randn(8, 3, 12288, generator=gen).to(BF)
    attention[:, 2, 8192:] = 0
    params = []
    for r in RANKS:
        torch.cuda.set_device(r)
        params.append(weights(snapshot, layer, r))
    fused = 'pm_next_norm' in params[0]
    reference = {}
    different = changed = total = 0
    # Identical inputs force 6, 7 or 8 rows through each of the same six experts.
    crowded = {count: 0 for count in (6, 7, 8)}
    for ids, valid in [([i], 1) for i in range(8)] + MIXED + [([1]*8, n) for n in crowded]:
        width = len(ids)
        order = [i if i is not None else 0 for i in ids]
        active = [i is not None and j < valid for j, i in enumerate(ids)]
        graphs, inputs, outputs = [], [], []
        for r, (peers, guard, programs) in enumerate(devices):
            torch.cuda.set_device(r)
            x = {k: v[order].cuda() for k, v in rows.items()}
            x.update(o_attn=attention[order, r].cuda(), positions=torch.tensor(
                [-1 if i is None else 20+i for i in ids], device=r),
                num_valid_tokens=torch.tensor([valid], device=r, dtype=torch.int32))
            y = dict(combined_out=torch.empty(width, H, device=r, dtype=BF), resid1=torch.empty_like(x['resid0']),
                     ffn_pre=torch.empty_like(x['attn_pre']), ffn_post=torch.empty_like(x['attn_post']),
                     ffn_comb=torch.empty_like(x['attn_comb']))
            if fused:
                y.update(pm_next_resid=torch.empty_like(x['resid0']), pm_next_norm_out=torch.empty_like(y['combined_out']),
                         pm_next_a_vals=torch.empty(width, H, device=r, dtype=U8),
                         pm_next_a_smma=torch.zeros(40, 32, 16, device=r, dtype=U8))
            graph = torch.cuda.CUDAGraph()
            ws = guard[128:-128]
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                ws.zero_()
                kernel.launch_w4a8_persistent_layer(**SPEC, **params[r], **x, **y, ws=ws, compiled=programs[fused],
                    allreduce_peer_ptrs=peers, rank=r, num_experts=384, top_k=6, routed_scaling_factor=1.5,
                    swiglu_limit=10., norm_eps=1e-20, pm_min_amax=1e-4)
            graphs.append(graph)
            inputs.append(x)  # Retain the allocations referenced by the captured pointers.
            outputs.append(y)
        for repeat in range(REPEATS):
            for r in RANKS:
                torch.cuda.set_device(r)
                graphs[r].replay()
            for r in RANKS:
                torch.cuda.synchronize(r)
            result = []
            for r, y in enumerate(outputs):
                assert not y['combined_out'].cpu()[[not ok for ok in active]].any()
                pieces = []
                for name, tensor in y.items():
                    if name == 'pm_next_a_smma':
                        tensor = tensor[:, :width, :4].transpose(0, 1).contiguous()
                    values = tensor.cpu()[active]
                    assert torch.isfinite(values).all(), (layer, ids, r, name)
                    pieces.append(values.view(U8).flatten(1))
                result.append(torch.cat(pieces, dim=1))
            assert all(torch.equal(x, result[0]) for x in result), (layer, ids, 'peer disagreement')
            for i, row in zip((j for j in ids[:valid] if j is not None), result[0], strict=True):
                digest = hashlib.sha256(row.numpy()).hexdigest()
                if width == 1:
                    different += digest != reference.setdefault(i, digest)
                elif valid in crowded and len(set(ids)) == 1:
                    crowded[valid] += digest != reference[i]
                else:
                    total += 1
                    changed += digest != reference[i]
        for _, guard, _ in devices:
            assert guard[:128].eq(0x5c).all() and guard[-128:].eq(0x5c).all()
    assert len(set(reference.values())) == 8
    print(json.dumps(dict(layer=layer, seed=seed, solo_repeats=8*(REPEATS-1), solo_changed=different,
                          mixed=total, mixed_changed=changed, crowded_changed=crowded,
                          digest=hashlib.sha256(''.join(reference.values()).encode()).hexdigest())), flush=True)
    return different == changed == 0 and not any(crowded.values())


if __name__ == '__main__':
    assert __debug__ and torch.cuda.device_count() == 3
    torch.set_num_threads(4)
    size = kernel.persistent_layer_workspace_nbytes(768, 8, oa=3072, full_tail=True)
    boxes, devices = [], []
    for r in RANKS:
        torch.cuda.set_device(r)
        torch.cuda.set_stream(torch.cuda.Stream(device=r))
        for peer in RANKS:
            if r != peer:
                assert torch.cuda.can_device_access_peer(r, peer)
                status, = runtime.cudaDeviceEnablePeerAccess(peer, 0)
                assert status == runtime.cudaError_t.cudaSuccess
        boxes.append(kernel.allocate_persistent_layer_inbox(96, 3, r))
    for r in RANKS:
        torch.cuda.set_device(r)
        programs = {}
        for fused in [True, False]:
            programs[fused] = kernel.compile_w4a8_persistent_layer(**SPEC, device=r, fuse_post_mhc=fused)
            load_programs(programs[fused])
        devices.append((kernel.pack_peer_ptrs_tensor(boxes, r, world_size=3),
                        torch.full((size + 256,), 0x5c, device=r, dtype=U8), programs))
    layers = list(map(int, sys.argv[2:])) or range(40)
    failed = [layer for layer in layers if not check(Path(sys.argv[1]), layer, devices)]
    if failed:
        raise SystemExit(f'Unstable layers: {failed}')
