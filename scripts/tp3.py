#!/usr/bin/env python3
"""Install an already trusted local Flash-1214 Hyperflare export. No downloads or key approvals."""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path


def validate(meta: dict, cfg: dict) -> None:
    core, model = meta["core"], meta["model"]
    if (core["signatures_verified"] is not True or core["tensor_parallel"] != 3
            or model["model_id"] != "deepseek-ai/DeepSeek-V4.1-Flash-1214"
            or meta["preparation"]["checkpoint_revision"] != cfg["SNAPSHOT"]):
        raise ValueError("expected a signed Flash-1214 TP3 core at the recipe revision")
    if (model["max_active"] != int(cfg["MAX_RUNNING_REQUESTS"])
            or model["prefill_chunk_size"] != int(cfg["CHUNKED_PREFILL_SIZE"])
            or model["max_sequence_tokens"] != int(cfg["CONTEXT_LENGTH"])):
        raise ValueError("expected four slots, 3840-token prefill and 1048576-token context")
    temp = meta["sampling_defaults"]["ranges"]["temperature"]
    spec = meta["speculation"]
    if cfg["TP3_MTP"] == "adaptive":
        params = {p["key"]: p["value"] for p in meta["preparation"].get("parameters", [])}
        if (spec["widths"] != [1, 2, 3, 4, 5, 6] or spec["fixed_width"] is not None
                or params.get("speculation.method") != "dspark" or params.get("speculation.draft_tokens") != 5
                or params.get("speculation.adaptive") is not True or params.get("speculation.mtp_only") is not False
                or not temp or struct.pack("f", temp["min"]) != struct.pack("f", 0.2) or temp["max"] != 1):
            raise ValueError("TP3_MTP=adaptive requires the DSpark MTP-5 export with temperatures 0.2..1")
    elif spec["widths"] != [] or temp != {"min": 0, "max": 1}:
        raise ValueError("TP3_MTP=off requires the E71 target-only graph with greedy support")
    if ([r["rank"] for r in meta["ranks"]] != [0, 1, 2]
            or any(r["architecture"] != [12, 0] or r["device_pools"] or r["external_extents"]
                   or r["async_transfers"] for r in meta["ranks"])):
        raise ValueError("expected three resident SM120 ranks")


PINS = ("flare", "approved.toml", "seccomp.json", "model/model.safetensors")


def stage(root: Path, core: Path, flare: Path, trust: Path, seccomp: Path, image: str, meta: dict) -> None:
    if root.exists():
        raise ValueError(f"{root} already exists. Use a new TP3_DIR for a different build.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        dest = Path(tmp) / "tp3"
        dest.mkdir(mode=0o700)
        for source, name in ((flare, "flare"), (trust, "approved.toml"), (seccomp, "seccomp.json")):
            shutil.copyfile(source, dest / name)
            (dest / name).chmod(0o500 if name == "flare" else 0o400)
        files = {c["name"]: c["bytes"] for c in meta["core"]["companions"]}
        for name, size in {**files, "model.safetensors": core.stat().st_size}.items():
            source = core.parent / name
            if (Path(name).is_absolute() or ".." in Path(name).parts or source.is_symlink()
                    or not source.is_file() or source.stat().st_mode & 0o222 or source.stat().st_size != size):
                raise ValueError(f"expected a read-only export file: {name}")
            link = dest / "model" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, link)
        pins = {name: hashlib.sha256((dest / name).read_bytes()).hexdigest() for name in PINS}
        receipt = dict(image=image, core_id=meta["core"]["core_id"], sha256=pins, companions=files,
                       mtp="adaptive" if meta["speculation"]["widths"] else "off")
        path = dest / "install.json"
        path.touch(mode=0o600)
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        dest.rename(root)


def installation(root: Path, *, mtp: str = "off", preview: bool = False) -> dict:
    path = root / "install.json"
    if not path.is_file():
        if preview:
            return {"image": "<TP3 image not installed>"}
        raise ValueError(f"missing {path}; install the signed export with scripts/tp3.py first")
    for entry in (root, path):
        info = entry.lstat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError(f"{entry} must be owned by you and not writable by group or others")
    record = json.loads(path.read_text())
    if record.get("mtp", "off") != mtp:
        raise ValueError(f"{root} does not match TP3_MTP={mtp}. Select the matching TP3_DIR.")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", record["image"]):
        raise ValueError("expected an immutable local Docker image ID")
    if not preview:
        for name in PINS:
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != record["sha256"][name]:
                raise ValueError(f"changed since installation: {name}")
        for name, size in record["companions"].items():
            file = root / "model" / name
            if not file.is_file() or file.stat().st_size != size:
                raise ValueError(f"missing or truncated model/{name}")
    return {k: record[k] for k in ("image", "core_id", "sha256")}


if __name__ == "__main__":
    import serve_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True, help="signed model.safetensors on the TP3_DIR filesystem")
    parser.add_argument("--flare", type=Path, required=True, help="trusted patched flare executable")
    parser.add_argument("--trust-store", type=Path, required=True, help="existing Hyperflare publisher approvals")
    parser.add_argument("--seccomp", type=Path, required=True, help="Hyperflare seccomp-io-uring.json")
    parser.add_argument("--image", required=True, help="local runtime image")
    args = parser.parse_args()
    try:
        config = serve_config.resolve(dict(os.environ), recipe="tp3")
        target = Path(config["TP3_DIR"])
        if args.core.name != "model.safetensors":
            raise ValueError("--core must point to model.safetensors")
        image_id = subprocess.check_output(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
        metadata = json.loads(subprocess.check_output([args.flare.resolve(), "inspect", "--json", "--tensor-parallel", "3",
                                                       "--trust-store", args.trust_store, args.core]))
        validate(metadata, config)
        stage(target, args.core, args.flare, args.trust_store, args.seccomp, image_id, metadata)
        print(f"Installed {installation(target, mtp=config['TP3_MTP'])['core_id']} at {target}")
    except (serve_config.ConfigError, ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
