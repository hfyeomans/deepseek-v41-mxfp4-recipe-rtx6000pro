#!/usr/bin/env python3
"""Read-only views of the checkpoint's Engram rows for the file and advice benchmarks."""
import json
import mmap
import os
from pathlib import Path
import struct

import torch

FP8_BLOCK = 32
DIM = 256
SCALE_COLS = DIM // FP8_BLOCK


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fh:
        n, = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(n)), 8 + n


def locate(snapshot: Path, layer: int) -> dict:
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"layers.{layer}.engram.embed."
    weight, scale = key + "weight", key + "scale"
    assert index[scale] == index[weight], "weight and scale must share a shard"
    shard = snapshot / index[weight]
    header, base = read_header(shard)
    w, s = header[weight], header[scale]
    assert w["dtype"] == "F8_E4M3" and s["dtype"] == "F8_E8M0", (w["dtype"], s["dtype"])
    w0, w1 = w["data_offsets"]
    s0, s1 = s["data_offsets"]
    return {
        "shard": shard, "rows": w["shape"][0], "dim": w["shape"][1],
        "w_off": base + w0, "w_len": w1 - w0,
        "s_off": base + s0, "s_len": s1 - s0,
    }


class MappedTable:
    def __init__(self, loc: dict, dim: int):
        self.loc = loc
        self.fd = os.open(loc["shard"], os.O_RDONLY)
        self.mm = mmap.mmap(self.fd, 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        self.mm.madvise(mmap.MADV_RANDOM)
        raw = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.base_addr = raw.data_ptr()
        w, s = loc["w_off"], loc["s_off"]
        self.weight = raw[w:w + loc["w_len"]].view(torch.float8_e4m3fn).view(loc["rows"], dim)
        self.scale = raw[s:s + loc["s_len"]].view(torch.float8_e8m0fnu).view(loc["rows"], dim // FP8_BLOCK)

    def gather_torch(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.weight.index_select(0, ids), self.scale.index_select(0, ids)
