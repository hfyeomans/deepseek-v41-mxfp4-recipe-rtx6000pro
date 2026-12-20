"""Post-score audit in a throwaway server. Never move mapped embedding tables."""
import hashlib
import json
import os

import torch


def tensor_hash(tensor, budget=32 << 20):
    digest = hashlib.sha256()
    t = tensor.detach()
    if t.numel():
        if not t.ndim:
            t = t.reshape(1)
        while t.ndim > 1 and t.size(0) == 1:
            t = t.squeeze(0)
        rows = max(1, budget // (t.nbytes // t.size(0)))
        for part in t.split(rows):
            chunk = part.cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(chunk.numpy())
    return digest.hexdigest()


def report(model, rank):
    weights, tables, arenas = {}, [], {}
    for name, tensor in model.named_parameters():
        if '.engram.embed.' in name:
            tables.append(name)
            continue
        assert tensor.nbytes < 12 * 2**30, name
        weights[name] = (str(tensor.dtype), tuple(tensor.shape), tensor.nbytes, tensor_hash(tensor))
    streams = {id(s): s for m in model.modules()
               if (s := getattr(getattr(m, 'quant_method', None), 'streamer', None)) is not None}
    stream, = streams.values()
    assert stream.n_cpu == 165
    for layer, arena in stream.arenas.items():
        st = os.fstat(arena.fd)
        assert arena.registered and st.st_size == arena.nbytes and arena.owner == (rank == 0)
        arenas[layer] = (st.st_dev, st.st_ino, st.st_size,
                         hashlib.sha256(arena.mm).hexdigest() if arena.owner else None)
    return dict(rank=rank, weights=weights, arenas=arenas, tables=sorted(tables))


def audit(model):
    rank = torch.distributed.get_rank()
    torch.cuda.synchronize()
    result = report(model, rank)
    with open(f'/tmp/e72-rank{rank}.json', 'x') as f:
        json.dump(result, f, sort_keys=True)
