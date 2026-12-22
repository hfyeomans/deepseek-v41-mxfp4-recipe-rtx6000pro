#!/usr/bin/env python3
"""Tests for scripts/serve_config.py and scripts/serve.sh.

No Docker or GPU: use DRY_RUN=1, --print or a stubbed launch. The wrong
implementations these are written against:
  - the registry drifting from the launcher the goldens were captured from (before any
    launcher change, 2026-10-08): the `resolved:` line and the `--print` docker command
    must stay byte-identical for the qualified profiles -> test_goldens.
  - a mistyped knob (KT_FOO) silently ignored, so an experiment runs the default while
    its log claims otherwise -> test_unknown_knob_refused.
  - a removed knob accepted again -> test_removed_knob_refused.
  - an unparsable value reaching docker (SGLang fails minutes later) -> test_mistyped_value.
  - a diagnostic knob (KT_TIMELINE) set on the host but never forwarded, so the overlay
    never sees it -> test_diagnostic_forwarded; and the converse: forwarded even when
    unset, which would change every default launch -> test_goldens (print-default).
  - the launcher forwarding env the registry does not know, or the overlay reading env
    the registry does not declare -> test_overlay_reads_declared (skipped without the overlay).
  - (T3.24a) a profile value silently losing to the registry default, or winning over the
    environment, so a serve runs a shape its log does not name -> test_profile_resolution_order;
    a profile carrying a mistyped / unknown / removed / unsafe knob -> test_profile_refusals;
    drift in the qualified default or the adaptive opt-in -> test_shipped_profiles_match_registry.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVE = ROOT / "scripts/serve.sh"
GOLDEN = ROOT / "scripts/tests/golden"
OVERLAY = Path(os.environ.get("OVERLAY_DIR", str(Path.home() / "dev/src/sglang-dsv41-overlay")))

sys.path.insert(0, str(ROOT / "scripts"))
import serve_config as sc  # noqa: E402

os.environ["DSV41_NO_LOCAL"] = "1"
BASE_ENV = {k: v for k, v in os.environ.items()
            if not (k.startswith((*sc.OWNED_PREFIXES, "TP3_")) or k in sc.BY_NAME)}
BASE_ENV.setdefault("HOME", str(Path.home()))


def launcher(args: list[str], **env: str) -> subprocess.CompletedProcess:
    script = SERVE if any(a in ("tp2", "tp3") for a in args) else SERVE.with_name("serve-hybrid.sh")
    return subprocess.run(["bash", str(script), *args], env={**BASE_ENV, **env},
                          capture_output=True, text=True, check=False)


def test_launcher_requires_an_explicit_recipe() -> None:
    def run(*args):
        return subprocess.run([SERVE, *args], env={**BASE_ENV, "DRY_RUN": "1"}, capture_output=True, text=True)

    help_text = run("--help")
    assert not help_text.returncode and all(s in help_text.stdout for s in ("tp2", "tp3", "--init-env", "--wait", "--print"))
    for args in ([], ["--print"], ["--init-env"], ["--profile=4gpu-sglang", "--print"]):
        p = run(*args)
        assert p.returncode == 2 and "legacy/serve.sh" in p.stderr and not p.stdout, p
    for recipe in ("tp2", "tp3"):
        old = subprocess.run([SERVE.with_name("serve-hybrid.sh"), recipe, "--print"], env=BASE_ENV,
                             capture_output=True, text=True, check=True)
        assert old.stdout == launcher([recipe, "--print"]).stdout


def test_private_recipe_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scripts = root / "scripts"
        shutil.copytree(ROOT / "scripts", scripts, ignore=shutil.ignore_patterns("tests", "fixtures", "__pycache__"))
        shutil.copytree(ROOT / "config/profiles", root / "config/profiles")
        (root / "evidence").symlink_to(ROOT / "evidence")
        (root / ".env").write_text("PROFILE=4gpu-sglang\nPORT=8010\n")
        docker = scripts / "docker"
        docker.write_text('''#!/bin/sh
echo "$*" >> "$HOME/calls"
case "$*" in
    ps*) printf 'red\\nblue\\n' ;;
    inspect*blue) echo 'blue-id /usr/local/bin/flare run --offline' ;;
    inspect*red) echo 'red-id taskset -c 16-31 python3 -m sglang.launch_server --tp 2' ;;
    rm*) exit 0 ;;
    *) exit 1 ;;
esac
''')
        docker.chmod(0o755)

        def run(*args, script="serve.sh", **env):
            return subprocess.run([scripts / script, *args], cwd=scripts,
                                  env=dict(PATH=f"{scripts}:{os.environ['PATH']}", HOME=tmp, **env),
                                  capture_output=True, text=True)

        tp2, tp3 = root / ".env.tp2", root / ".env.tp3"
        for recipe, path, knob in (("tp2", tp2, "KT_NUM_GPU_EXPERTS=219"), ("tp3", tp3, "TP3_MTP=off")):
            before = run(recipe, "--print")
            assert not before.returncode and ":8000" in before.stdout and not path.exists(), before
            assert run(recipe, "--init-env", "--wait").returncode == 2 and not path.exists()
            assert run(recipe, "--init-env").returncode == 0
            assert path.stat().st_mode & 0o777 == 0o600
            assert all(not s or s.startswith("#") for s in path.read_text().splitlines())
            assert knob in path.read_text() and "PORT=8000" in path.read_text()
            assert run(recipe, "--print").stdout == before.stdout
        assert not (root / "calls").exists()

        key = root / "private key"
        key.write_text("not-for-logs\n")
        key.chmod(0o600)
        tp2.write_text("PROFILE=adaptive\nPORT=8111\nCONTAINER_NAME=red\n")
        tp3.write_text("TP3_MTP=adaptive\nPORT=8222\nCONTAINER_NAME=blue\nAPI_KEY_FILE='{repo}/private key'\n")
        assert run("tp3", "--init-env").returncode == 2
        a = run("tp2", "--print")
        assert not a.returncode and "profile=adaptive" in a.stdout and "gpu=204" in a.stdout and ":8111" in a.stdout, a
        b = run("tp3", "--print")
        assert not b.returncode and "tp3-adaptive/model" in b.stdout and ":8222" in b.stdout, b
        assert f"{key}:/run/secrets/api-key:ro" in shlex.split(b.stdout.splitlines()[1])
        assert "not-for-logs" not in b.stdout + b.stderr
        assert "gpu=219" in run("tp2", "--print", PROFILE="qualified").stdout
        override = run("tp3", "--print", PORT="8333", TP3_MTP="off")
        assert ":8333" in override.stdout and "--mtp" not in override.stdout and "/tp3/model" in override.stdout
        assert run("tp3", script="stop.sh", CONTAINER_NAME="red").returncode == 2
        assert not run("tp3", script="stop.sh").returncode
        assert not run("tp2", script="stop.sh").returncode
        calls = (root / "calls").read_text().splitlines()
        assert [c for c in calls if c.startswith("rm ")] == ["rm -f blue-id", "rm -f red-id"], calls
        (root / "calls").unlink()

        for recipe, path, bad in (("tp2", tp2, "PROFILE=developer"), ("tp2", tp2, "TP3_MTP=adaptive"),
                                  ("tp2", tp2, "ALLOW_UNTESTED_FIT=1"), ("tp3", tp3, "MAX_RUNNING_REQUESTS=8"),
                                  ("tp3", tp3, "TP_GPU_IDS=0,2"), ("tp3", tp3, "KT_CPUINFER=4"),
                                  ("tp3", tp3, "BIND_ADDRESS=0.0.0.0"), ("tp3", tp3, "PORT=1\nPORT=2"),
                                  ("tp3", tp3, "API_KEY=not-for-logs"), ("tp3", tp3, "export API_KEY=not-for-logs")):
            path.write_text(bad + "\n")
            error = run(recipe, "--print")
            assert error.returncode == 2 and "FAIL config:" in error.stderr and "not-for-logs" not in error.stderr, error
            assert run(recipe, script="stop.sh").returncode == 2
        assert not (root / "calls").exists()
        tp2.unlink()
        assert run("tp2", "--print", PROFILE="tp3").returncode == 2
        assert run("tp2", "--print").returncode == 0


def test_helpers_respect_private_settings_without_shell_expansion() -> None:
    import evidence_manifest

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scripts = root / "scripts"
        scripts.mkdir()
        for name in ("serve_config.py", "openai_client.py", "evidence_manifest.py", "release-smoke.sh"):
            shutil.copy(ROOT / "scripts" / name, scripts)
        (root / "config").symlink_to(ROOT / "config")
        (root / ".env.tp2").write_text("SERVED_MODEL_NAME=Flash $literal\nCONTAINER_NAME=live.tp2\n")
        (root / ".env.tp3").write_text("MANIFEST_DIR={repo}/three\n")
        docker = scripts / "docker"
        docker.write_text('#!/bin/sh\n[ "$1" = ps ] && echo live.tp2\n')
        docker.chmod(0o755)
        env = {"HOME": tmp, "PATH": f"{scripts}:{os.environ['PATH']}"}
        p = subprocess.run([scripts / "release-smoke.sh", "units"], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "live.tp2 exists" in p.stderr, p
        record = evidence_manifest.finalize({"resolved_line": "three-card launch"})
        (root / "three").mkdir()
        (root / "three/current.json").write_text(json.dumps(record))
        p = subprocess.run([scripts / "evidence_manifest.py", "show", "--recipe", "tp3"],
                           env=env, capture_output=True, text=True)
        assert p.returncode == 0 and "three-card launch" in p.stdout, p


def fake_sysfs_9955wx(tmp: str) -> None:
    for cpu in range(32):
        d = Path(tmp) / f"cpu{cpu}/topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(f"{cpu % 16},{cpu % 16 + 16}\n")


def test_serial_shard_load() -> None:
    opt = "--model-loader-extra-config"
    for profile in ("qualified", "adaptive"):
        default = launcher(["--print"], PROFILE=profile)
        assert default.returncode == 0, default.stderr
        for switch in ("0", "1"):
            p = launcher(["--print"], PROFILE=profile, SERIAL_SHARD_LOAD=switch)
            assert not p.returncode, p.stderr
            line, command = p.stdout.splitlines()
            args = shlex.split(command)
            assert args.count(opt) == int(switch), args
            if switch == "1":
                assert default.stdout.splitlines()[1] == command
                assert "shard_reader=serial" in line
                assert args[args.index(opt) + 1] == '{"enable_multithread_load":false}'
    for sep in (" ", "="):
        extra = opt + sep + '{"num_threads":4}'
        p = launcher(["--print"], PROFILE="developer", EXTRA_SERVER_ARGS=extra)
        assert p.returncode == 2 and "SERIAL_SHARD_LOAD" in p.stderr, p
        p = launcher(["--print"], PROFILE="developer", SERIAL_SHARD_LOAD="0", EXTRA_SERVER_ARGS=extra)
        assert p.returncode == 0 and p.stdout.count(opt) == 1, p


def test_wait_owns_one_launch() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        events = root / "events"
        (root / "snapshots" / sc.resolve({})["SNAPSHOT"]).mkdir(parents=True)
        (root / "python/sglang").mkdir(parents=True)
        for name, body in {
            "docker": '''case $1 in
                run) echo run >> "$EVENTS"; echo new-id ;;
                inspect) [[ $* == *new-id* ]] && echo true ;;
                rm) echo "$*" >> "$EVENTS" ;;
                *) exit 2 ;;
            esac''',
            "nvidia-smi": 'printf "0, %s\\n1, 0\\n" "${BUSY:-0}"',
            "ss": "exit 0",
            "python3": '''case $1 in
                */evidence_manifest.py) echo manifest >> "$EVENTS" ;;
                */wait-ready.py) shift; echo "probe $*" >> "$EVENTS"; exit "$PROBE_RC" ;;
                *) exec "$PYTHON" "$@" ;;
            esac''',
        }.items():
            tool = root / name
            tool.write_text("#!/bin/bash\n" + body + "\n")
            tool.chmod(0o755)
        env = dict(PATH=f"{root}:{os.environ['PATH']}", EVENTS=str(events), PYTHON=sys.executable,
                   HF_MODEL_DIR=tmp, OVERLAY_DIR=tmp, KERNEL_CACHE_DIR="", PORT="8321", PROBE_RC="0")
        assert launcher(["--wait", "--print"], **env).returncode == 0
        busy = launcher(["--wait"], BUSY="4096", **env)
        assert busy.returncode and "GPU memory in use" in busy.stdout and not events.exists(), busy
        for args, rc in [([], 0), (["--wait"], 1), (["--wait"], 0)]:
            events.write_text("")
            env["PROBE_RC"] = str(rc)
            result = launcher(args, **env)
            assert result.returncode == rc, result
            lines = events.read_text().splitlines()
            assert lines[:2] == ["run", "manifest"], lines
            if args:
                assert lines[2].startswith("probe ") and "--strict" in lines[2] and "--container new-id" in lines[2]
                assert lines[3:] == (["rm -f new-id"] if rc else []), lines
                assert "scripts/wait-ready.py --recipe" not in result.stdout
            else:
                assert len(lines) == 2 and "scripts/wait-ready.py --recipe tp2 --strict --container new-id" in result.stdout


def test_qualified_default_and_adaptive_opt_in() -> None:
    default = launcher(["--print"])
    assert default.returncode == 0, default.stderr
    assert default.stdout == launcher(["--print"], PROFILE="qualified").stdout
    p = launcher(["--print"], PROFILE="adaptive")
    assert p.returncode == 0, p.stderr
    line, cmd = p.stdout.splitlines()
    assert "gpu=204 cpu=180" in line and "profile=adaptive " in line, line
    args = shlex.split(cmd)
    for opt, value in {"--kt-num-gpu-experts": "204", "--speculative-algorithm": "DSPARK",
                       "--speculative-dspark-block-size": "5", "--max-total-tokens": "1064960",
                       "--speculative-dspark-sps-table-path": "/tmp/compact.json"}.items():
        assert args.count(opt) == 1 and args[args.index(opt) + 1] == value, opt
    assert "SGLANG_RAGGED_VERIFY_MODE=compact" in args and "E61E_DRAIN" not in cmd
    for mount, digest in [("/expert-map.json", "1f8894e00a2c139086da9d0dea3cda1fb9919820a96eae4381dc2ca7fee5e2a6"),
                          ("/tmp/compact.json", "0a61b0f1123a12d01925aa2d64da3d95d79ae155dd72fc05e871ab892eff46a8")]:
        source, = [a.split(":")[0] for a in args if a.endswith(f":{mount}:ro")]
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == digest, source
    for env in ({}, {"DSPARK": "0"}, {"CONTEXT_LENGTH": "65536"},
                {"SNAPSHOT": "1bae0e1088993b9b82de08f59de5be5a34e42170"},
                {"CONTEXT_LENGTH": "1048576", "MAX_RUNNING_REQUESTS": "1", "MEM_FRACTION_STATIC": "0.962"}):
        p = launcher(["--print"], **env)
        assert p.returncode == 0, p.stderr
        assert "gpu=219 cpu=165" in p.stdout and "profile=qualified " in p.stdout
        assert "--speculative" not in p.stdout and "compact.json" not in p.stdout and "RAGGED" not in p.stdout


def test_adaptive_fit_cannot_be_partially_overridden() -> None:
    for key, value in [("KT_NUM_GPU_EXPERTS", "219"), ("KT_EXPERT_MAP", ""), ("DSPARK_K", "2"),
                       ("DSPARK", "0"), ("DSPARK_SPS_TABLE", ""), ("CONTEXT_LENGTH", "65536"),
                       ("MEM_FRACTION_STATIC", "0.935"), ("MAX_TOTAL_TOKENS", ""), ("CUDA_GRAPH_BS", "1 2 4")]:
        p = launcher(["--print"], PROFILE="adaptive", **{key: value})
        assert p.returncode == 2 and key in p.stderr, (key, p.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "python/sglang/srt/layers").mkdir(parents=True)
        p = launcher(["--print"], PROFILE="adaptive", OVERLAY_DIR=tmp)
        assert p.returncode == 2 and "0065" in p.stderr and "0066" in p.stderr, p.stderr


def test_explicit_tp_pair() -> None:
    for env, pair in [({}, "0,1"), ({"TP_GPU_IDS": "0,2"}, "0,2")]:
        p = launcher(["--print"], **env)
        assert p.returncode == 0, p.stderr
        line, command = p.stdout.splitlines()
        args = shlex.split(command)
        assert args[args.index("--gpus") + 1] == f'"device={pair}"', command
        assert f"tp_gpu_ids={pair} " in line and args[args.index("--tp") + 1] == "2"
    for bad in ("", "all", "1", "1,1", "01,1", "1,0", "0,1,2", "0,-1", "0, 2"):
        p = launcher(["--print"], TP_GPU_IDS=bad)
        assert p.returncode == 2 and "TP_GPU_IDS" in p.stderr, (bad, p.stderr)


def test_resolve_from_checkout_root() -> None:
    result = subprocess.check_output(
        [sys.executable, "-c", "import os, serve_config as sc; print(sc.resolve(os.environ, recipe='tp3')['SNAPSHOT'])"],
        cwd=ROOT, env={"HOME": str(ROOT), "PYTHONPATH": "scripts", "DSV41_NO_LOCAL": "1"}, text=True,
    )
    assert result.strip() == sc.resolve({})["SNAPSHOT"]


def test_explicit_recipe_preview() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "key file"
        key.write_text("keep-this-key-out-of-docker\n")
        key.chmod(0o600)
        env = dict(HOME=tmp, API_KEY_FILE="~/key file", PORT="8721", SERVED_MODEL_NAME="local")
        old = launcher(["--print"], **env)
        for recipe, engine, ids in [("tp2", "sglang", "0,1"), ("tp3", "hyperflare", "0,1,2")]:
            result = launcher([recipe, "--wait", "--print"], **env)
            assert result.returncode == 0, result
            summary, command = result.stdout.splitlines()
            assert all(field in summary for field in (f"engine={engine}", f"tp_gpu_ids={ids} ", "slots=4",
                       "8108c1f477ea07125394e8be834696f6f9b13cfe", "http://127.0.0.1:8721", "local")), summary
            assert key.read_text().strip() not in result.stdout + result.stderr
            args = shlex.split(command)
            assert args[args.index("--gpus") + 1] == f'"device={ids}"'
            assert f"{key}:/run/secrets/api-key:ro" in args
            assert "--pull" in args and args[args.index("--pull") + 1] == "never"
            if recipe == "tp2":
                assert command == old.stdout.splitlines()[1] and "context=262144" in summary
            else:
                assert "context=1048576" in summary and "sglang" not in command
                assert "--offline" in args and "--verify-weights" in args and "--no-advertise" in args
                assert not {"--dangerously-approve-key", "--privileged", "--ipc=host", "--ipc"} & set(args)
                security = {args[i + 1] for i, arg in enumerate(args) if arg == "--security-opt"}
                assert security == {"no-new-privileges", f"seccomp={tmp}/.cache/dsv41-recipe/tp3/seccomp.json"}
                for flag, value in {"--user": f"{os.getuid()}:{os.getgid()}", "--cap-drop": "ALL",
                                    "--port": "8721", "--host": "127.0.0.1",
                                    "--api-key-file": "/run/secrets/api-key", "--served-model-name": "local",
                                    "--max-concurrency": "4", "--kv-cache-limit": "1114112", "--kv-cache-extend": "off",
                                    "--embedding-table-storage": "hybrid", "--embedding-table-cache-size": "112G"}.items():
                    assert args[args.index(flag) + 1] == value, command
        assert list(Path(tmp).iterdir()) == [key], "preview must not install or start anything"


def test_tp3_adaptive_uses_a_separate_export_and_explicit_draft_flags() -> None:
    with tempfile.TemporaryDirectory() as home:
        preview = launcher(["tp3", "--print"], HOME=home, TP3_MTP="adaptive")
        assert preview.returncode == 0, preview.stderr
        line, command = preview.stdout.splitlines()
        args = shlex.split(command)
        assert "drafts=adaptive" in line and "temperature=0.2..1" in line
        assert f"{home}/.cache/dsv41-recipe/tp3-adaptive/model:/model:ro" in args
        assert args[args.index("--mtp-draft-tokens") + 1] == "5"
        assert "--mtp-adaptive-verification" in args and "--scheduler-policy" not in args
        default = launcher(["tp3", "--print"], HOME=home)
        assert default.stdout == launcher(["tp3", "--print"], HOME=home, TP3_MTP="off").stdout
        assert "drafts=off" in default.stdout and "--mtp" not in default.stdout
        for recipe, mode in [("tp3", "on"), ("tp3", ""), ("tp2", "adaptive")]:
            bad = launcher([recipe, "--print"], HOME=home, TP3_MTP=mode)
            assert bad.returncode == 2 and "TP3_MTP" in bad.stderr, bad
        assert not list(Path(home).iterdir())


def test_tp3_does_not_fall_back_or_accept_tp2_settings() -> None:
    for choice in (["tp4"], ["tp3", "tp2"], ["tp3", "tp3"]):
        assert launcher([*choice, "--print"]).returncode == 2
    for name, value in (("TP_GPU_IDS", "0,1"), ("PROFILE", "adaptive"), ("SNAPSHOT", "other"),
                        ("EXTRA_SERVER_ARGS", "--no-verify"), ("KT_MAX_DEFERRED", "3"), ("DSPARK", "1"),
                        ("CONTEXT_LENGTH", "262144"), ("ENGRAM_PACKED_DIR", "/missing"), ("TP3_DIRR", "/wrong"),
                        ("BIND_ADDRESS", "0.0.0.0"), ("PORT", "70000"), ("API_KEY_FILE", "/missing")):
        p = launcher(["tp3", "--print"], **{name: value})
        assert p.returncode == 2 and name in p.stderr, (name, p)
    with tempfile.TemporaryDirectory() as tmp:
        result = launcher(["tp3"], HOME=tmp, PORT="8789")
        assert result.returncode and "install" in result.stderr and not list(Path(tmp).iterdir()), result


def test_tp3_install_requires_the_signed_resident_target_and_unchanged_files() -> None:
    import json
    import tp3

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = sc.resolve({"HOME": tmp}, recipe="tp3")
        src = root / "model.safetensors"
        data = root / "weights/layer.safetensors"
        data.parent.mkdir()
        for f in (src, data, root / "flare", root / "approved.toml", root / "seccomp.json"):
            f.write_bytes(b"demo")
            f.chmod(0o555 if f.name == "flare" else 0o444)
        meta = {"model": {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "max_active": 4,
                          "prefill_chunk_size": 3840, "max_sequence_tokens": 1048576},
                "preparation": {"checkpoint_revision": "8108c1f477ea07125394e8be834696f6f9b13cfe"},
                "core": {"core_id": "a" * 64, "signatures_verified": True, "tensor_parallel": 3,
                         "companions": [{"name": "weights/layer.safetensors", "bytes": 4}]},
                "speculation": {"widths": []}, "sampling_defaults": {"ranges": {"temperature": {"min": 0, "max": 1}}},
                "ranks": [{"rank": i, "architecture": [12, 0], "async_transfers": [], "external_extents": [],
                           "device_pools": []} for i in range(3)]}
        for section, key, wrong in [("core", "signatures_verified", False), ("speculation", "widths", [5]),
                                    ("preparation", "checkpoint_revision", "other"), ("model", "max_active", 1)]:
            change = json.loads(json.dumps(meta))
            change[section][key] = wrong
            try:
                tp3.validate(change, cfg)
            except ValueError:
                continue
            raise AssertionError(f"accepted wrong {key}")
        tp3.validate(meta, cfg)
        target = Path(cfg["TP3_DIR"])
        tp3.stage(target, src, root / "flare", root / "approved.toml", root / "seccomp.json", "sha256:" + "b" * 64, meta)
        assert (target / "model/weights/layer.safetensors").samefile(data)
        assert tp3.installation(target)["core_id"] == "a" * 64
        for path, private, unsafe in [(target, 0o700, 0o777), (target / "install.json", 0o600, 0o664)]:
            assert path.stat().st_mode & 0o777 == private
            path.chmod(unsafe)
            bad = launcher(["tp3", "--print"], HOME=tmp)
            assert bad.returncode == 2 and str(path) in bad.stderr, bad
            path.chmod(private)
        for path in ("flare", "model/weights/layer.safetensors"):
            file = target / path
            file.rename(file.with_suffix(".old"))
            file.write_bytes(b"bad!" if path == "flare" else b"short")
            fail = launcher(["tp3"], HOME=tmp)
            assert fail.returncode and path in fail.stderr, fail
            file.unlink()
            file.with_suffix(".old").rename(file)

        adaptive = sc.resolve({"HOME": tmp, "TP3_MTP": "adaptive"}, recipe="tp3")
        other = Path(adaptive["TP3_DIR"])
        predictor = json.loads(json.dumps(meta))
        predictor["speculation"] = {"widths": [1, 2, 3, 4, 5, 6], "fixed_width": None}
        predictor["sampling_defaults"]["ranges"]["temperature"]["min"] = 0.20000000298023224
        predictor["preparation"]["parameters"] = [
            {"key": "speculation.method", "value": "dspark"}, {"key": "speculation.draft_tokens", "value": 5},
            {"key": "speculation.adaptive", "value": True}, {"key": "speculation.mtp_only", "value": False}]
        tp3.validate(predictor, adaptive)
        above = {"ranges": {"temperature": {"min": 0.20000001788139343, "max": 1}}}
        for bad, selection in [(predictor, cfg), (meta, adaptive),
                               ({**predictor, "sampling_defaults": above}, adaptive),
                               ({**predictor, "sampling_defaults": meta["sampling_defaults"]}, adaptive),
                               ({**predictor, "preparation": meta["preparation"]}, adaptive),
                               ({**predictor, "speculation": {"widths": [6], "fixed_width": 6}}, adaptive)]:
            try:
                tp3.validate(bad, selection)
            except ValueError:
                continue
            raise AssertionError("accepted incompatible TP3 core")
        tp3.stage(other, src, root / "flare", root / "approved.toml", root / "seccomp.json", "sha256:" + "c" * 64, predictor)
        for folder, mode in [(target, "adaptive"), (other, "off")]:
            bad = launcher(["tp3", "--print"], HOME=tmp, TP3_DIR=str(folder), TP3_MTP=mode)
            assert bad.returncode == 2 and "TP3_MTP" in bad.stderr, bad
        preview = launcher(["tp3", "--print"], HOME=tmp, TP3_MTP="adaptive")
        assert "sha256:" + "c" * 64 in preview.stdout, preview.stderr

        for cmd, body in {
            "docker": '[ "$1" = run ] && echo tp3-id',
            "nvidia-smi": 'echo "0, 0, 97309\n1, 500, $FREE\n2, 0, 97309"',
            "ss": "exit 0",
            "python3": 'case $1 in */evidence_manifest.py) echo manifest;; *) exec "$PYTHON" "$@";; esac',
        }.items():
            (root / cmd).write_text("#!/bin/sh\n" + body + "\n")
            (root / cmd).chmod(0o755)
        env = dict(HOME=tmp, TP3_MTP="adaptive", PATH=f"{tmp}:{os.environ['PATH']}", PYTHON=sys.executable)
        low = launcher(["tp3"], FREE="96809", **env)
        assert low.returncode and "GPU1" in low.stdout and "96809" in low.stdout, low
        started = launcher(["tp3"], FREE="96955", **env)
        assert not started.returncode, started
        assert "TP3_MTP=adaptive scripts/wait-ready.py --recipe tp3 --strict --container tp3-id" in started.stdout, started


def test_hub_shared_blobs_are_visible_only_for_selected_snapshot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        hub = Path(tmp) / "test hub"
        repo = hub / "models--example"
        (repo / "blobs").mkdir(parents=True)
        for rev, digit in [("current", "a"), ("other", "b")]:
            snap = repo / "snapshots" / rev
            snap.mkdir(parents=True)
            payload = hub / "blobs" / (digit * 2) / (digit * 64)
            payload.parent.mkdir(parents=True)
            payload.write_bytes(b"weights")
            link = repo / "blobs" / (digit * 64)
            link.symlink_to(os.path.relpath(payload, link.parent))
            (snap / "model.safetensors").symlink_to(os.path.relpath(link, snap))
        env = {"HF_MODEL_DIR": str(repo), "SNAPSHOT": "current"}
        p = launcher(["--print"], **env)
        assert p.returncode == 0, p.stderr
        args = shlex.split(p.stdout.splitlines()[1])
        blob = 'blobs/aa/' + 'a' * 64
        assert f"{hub}/{blob}:/{blob}:ro" in args
        assert "blobs/bb" not in p.stdout and f"{hub}/blobs:/blobs" not in p.stdout
        (hub / blob).unlink()
        p = launcher(["--print"], **env)
        assert p.returncode == 2 and "model.safetensors" in p.stderr, p.stderr


def test_goldens() -> None:
    cases = {
        "resolved-default.txt": ([], {"DRY_RUN": "1"}),
        "resolved-512k-1slot.txt": ([], {"DRY_RUN": "1", "CONTEXT_LENGTH": "524288",
                                         "MAX_RUNNING_REQUESTS": "1", "MEM_FRACTION_STATIC": "0.962"}),
        "resolved-262k-226-4096.txt": ([], {"DRY_RUN": "1", "CONTEXT_LENGTH": "262144", "MAX_RUNNING_REQUESTS": "1",
                                            "KT_NUM_GPU_EXPERTS": "226", "CHUNKED_PREFILL_SIZE": "4096"}),
        "resolved-dspark-208.txt": ([], {"DRY_RUN": "1", "DSPARK": "1", "KT_NUM_GPU_EXPERTS": "208",
                                         "MEM_FRACTION_STATIC": "0.935", "CONTEXT_LENGTH": "65536"}),
        "resolved-ngram.txt": ([], {"DRY_RUN": "1", "NGRAM": "1"}),
        "print-default.txt": (["--print"], {}),
        "print-adaptive.txt": (["--print"], {"PROFILE": "adaptive"}),
        "print-empties-extras.txt": (["--print"], {"PROFILE": "developer", "CUDA_GRAPH_BS": "", "MAX_TOTAL_TOKENS": "",
                                                   "EXTRA_DOCKER_ENV": "CUDA_LAUNCH_BLOCKING=1 KT_TIMELINE=1",
                                                   "EXTRA_SERVER_ARGS": "--log-level debug"}),
    }
    with tempfile.TemporaryDirectory() as tmp:
        fake_sysfs_9955wx(tmp)
        home = str(Path(tmp) / "home")
        for name, (args, env) in cases.items():
            p = launcher(args, HOME=home, DSV41_SYSFS_CPU=tmp, **env)
            assert p.returncode == 0, (name, p.returncode, p.stderr)
            want = (GOLDEN / name).read_text()
            got = p.stdout.replace(str(ROOT), "<repo>").replace(home, "~")
            assert got == want, f"{name} drifted:\n--- want\n{want}\n--- got\n{got}"


def test_unknown_knob_refused() -> None:
    p = launcher([], DRY_RUN="1", KT_FOO="1")
    assert p.returncode == 2 and "FAIL config: unknown knob(s) KT_FOO" in p.stderr, (p.returncode, p.stderr)
    p = launcher([], DRY_RUN="1", KT_FOO="1", ALLOW_UNKNOWN_KNOBS="1", PROFILE="developer")
    assert p.returncode == 0 and p.stdout.startswith("resolved:"), (p.returncode, p.stderr)
    for typo in ("ENGRAM_FILE_PREFECTH", "SGLANG_DSV41_EXPANDABLE_SEGMENT", "MEM_FRACTION_STATC",
                 "CUDA_GRAPH_MAX_BS_DECODE", "EXTRA_SERVER_ARG", "CONTEXT_LENGTHH"):
        p = launcher([], DRY_RUN="1", **{typo: "1"})
        assert p.returncode == 2 and f"unknown knob(s) {typo}" in p.stderr, (typo, p.returncode, p.stderr)
    p = launcher([], DRY_RUN="1", CUDA_VISIBLE_DEVICES="0,1", HF_TOKEN="x", SGLANG_UNRELATED="1")
    assert p.returncode == 0 and p.stdout.startswith("resolved:"), (p.returncode, p.stderr)


def test_context_ceiling_refused() -> None:
    p = launcher([], DRY_RUN="1", CONTEXT_LENGTH="2097152", MAX_RUNNING_REQUESTS="1", MEM_FRACTION_STATIC="0.962")
    assert p.returncode == 2 and "CONTEXT_LENGTH=2097152: the ladder stops at 1M" in p.stderr, (p.returncode, p.stderr)
    p = launcher([], DRY_RUN="1", CONTEXT_LENGTH="1048576", MAX_RUNNING_REQUESTS="1", MEM_FRACTION_STATIC="0.962")
    assert p.returncode == 0, (p.returncode, p.stderr)


def test_bind_and_key() -> None:
    """T3.43a / R4 / R5: empty BIND_ADDRESS is loopback, a non-loopback bind needs a key (or the developer
    profile), and API_KEY_FILE must be a regular one-line file - a directory or a two-line file used to
    launch a healthy server that 401-ed every client."""
    assert sc.resolve({"BIND_ADDRESS": ""})["BIND_ADDRESS"] == "127.0.0.1"
    p = launcher(["--print"], BIND_ADDRESS="")
    assert p.returncode == 0 and "-p 127.0.0.1:8000:30000" in p.stdout, (p.returncode, p.stdout, p.stderr)
    p = launcher([], DRY_RUN="1", BIND_ADDRESS="0.0.0.0")
    assert p.returncode == 2 and "BIND_ADDRESS=0.0.0.0 without API_KEY_FILE" in p.stderr, (p.returncode, p.stderr)
    p = launcher([], DRY_RUN="1", BIND_ADDRESS="0.0.0.0", PROFILE="developer")
    assert p.returncode == 0, (p.returncode, p.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        one = Path(tmp, "one"); one.write_text("sk-test-token\n")
        two = Path(tmp, "two"); two.write_text("sk-a\nsk-b\n")
        one.chmod(0o600)
        two.chmod(0o600)
        for path, msg in ((tmp, "not a regular file"), (str(two), "expected exactly one non-empty line, found 2"),
                          (str(Path(tmp, "missing")), "not a regular file")):
            p = launcher([], DRY_RUN="1", API_KEY_FILE=path)
            assert p.returncode == 2 and f"API_KEY_FILE={path}: {msg}" in p.stderr, (path, p.returncode, p.stderr)
        p = launcher(["--print"], BIND_ADDRESS="0.0.0.0", API_KEY_FILE=str(one))
        assert p.returncode == 0 and "sk-test-token" not in p.stdout and "--api-key" not in p.stdout, (p.stdout, p.stderr)
        assert f"{one}:/run/secrets/api-key:ro" in p.stdout and "SGLANG_API_KEY_FILE=/run/secrets/api-key" in p.stdout, p.stdout
        import openai_client
        assert openai_client.read_api_key(str(one)) == "sk-test-token"
        (Path(tmp) / "python/sglang/srt").mkdir(parents=True)
        old = launcher(["tp2", "--print"], OVERLAY_DIR=tmp, API_KEY_FILE=str(one))
        assert old.returncode == 2 and "0068" in old.stderr and "0069" in old.stderr, old.stderr
        assert "sk-test-token" not in old.stdout + old.stderr
        assert launcher(["tp2", "--print"], OVERLAY_DIR=tmp).returncode == 0


def test_launchers_refuse_shared_key_files() -> None:
    with tempfile.TemporaryDirectory() as home:
        key = Path(home) / "key"
        key.write_text("private-test-value\n")
        for mode in (0o640, 0o604):
            key.chmod(mode)
            for recipe in ("tp2", "tp3"):
                result = launcher([recipe, "--print"], HOME=home, API_KEY_FILE=str(key))
                assert result.returncode == 2 and "0600" in result.stderr, result
                assert "private-test-value" not in result.stdout + result.stderr
                assert key.stat().st_mode & 0o777 == mode


def test_literal_keys_never_reach_launch_output_or_manifests() -> None:
    cases = [
        ("EXTRA_SERVER_ARGS", "--api-key first --admin-api-key sample-secret"),
        ("EXTRA_SERVER_ARGS", "--api-key=sample-secret"),
        ("EXTRA_SERVER_ARGS", "--admin-api-key=sample-secret"),
        ("EXTRA_DOCKER_ENV", "DEBUG=1 SGLANG_API_KEY=sample-secret"),
        ("EXTRA_DOCKER_ARGS", "--env=API_KEY=sample-secret"),
        ("EXTRA_DOCKER_ARGS", "-e OPENAI_API_KEY=sample-secret"),
    ]
    for name, value in cases:
        for profile in ("qualified", "developer"):
            result = launcher(["--print"], PROFILE=profile, **{name: value})
            assert "sample-secret" not in result.stdout + result.stderr, (profile, name)
            assert result.returncode == 2 and "API_KEY_FILE" in result.stderr
    with tempfile.TemporaryDirectory() as tmp:
        profile = _profile(tmp, "developer", "EXTRA_SERVER_ARGS=--api-key sample-secret\n")
        try:
            sc.resolve({"PROFILE": profile})
        except sc.ConfigError as exc:
            assert "sample-secret" not in str(exc)
        else:
            raise AssertionError("profile key would enter the manifest")


def test_tp2_publishes_and_probes_the_same_loopback_address() -> None:
    for bind, host in [("localhost", "127.0.0.1"), ("::1", "[::1]"), ("[::1]", "[::1]")]:
        env = dict(BIND_ADDRESS=bind, PORT="8011")
        p = launcher(["tp2", "--print"], **env)
        assert p.returncode == 0, p.stderr
        summary, command = p.stdout.splitlines()
        args = shlex.split(command)
        assert args[args.index("-p") + 1] == f"{host}:8011:30000", bind
        assert f"endpoint=http://{host}:8011 " in summary
        assert sc.endpoint_lines(sc.resolve(env))[0] == f"URL=http://{host}:8011"
    assert launcher(["tp2", "--print"], BIND_ADDRESS="::").returncode == 2
    assert launcher(["tp3", "--print"], BIND_ADDRESS="::1").returncode == 2
    assert sc.endpoint_lines(sc.resolve({"BIND_ADDRESS": "::"}))[0] == "URL=http://[::1]:8000"


def test_endpoint_defaults() -> None:
    assert sc.endpoint_lines(sc.resolve({})) == ["URL=http://127.0.0.1:8000", "MODEL=dsv41-flash-hybrid", "CONTAINER=dsv41-kt"]
    assert sc.endpoint_lines(sc.resolve({"BIND_ADDRESS": "0.0.0.0", "PORT": "8011", "CONTAINER_NAME": "x"}))[0::2] == \
        ["URL=http://127.0.0.1:8011", "CONTAINER=x"]
    p = subprocess.run([sys.executable, str(ROOT / "scripts/serve_config.py"), "endpoint"], env=BASE_ENV,
                       capture_output=True, text=True, check=False)
    assert p.returncode == 0 and p.stdout.splitlines()[0] == "URL=http://127.0.0.1:8000", (p.stdout, p.stderr)
    p = subprocess.run([sys.executable, str(ROOT / "scripts/wait-ready.py"), "--help"], env=BASE_ENV,
                       capture_output=True, text=True, check=False)
    assert "8010" not in p.stdout, p.stdout


def test_removed_knob_refused() -> None:
    for name in ("KT_B2_UVA_EXPERTS", "KT_B2_MAX_TOKENS"):
        p = launcher([], DRY_RUN="1", **{name: "1"})
        assert p.returncode == 2 and "removed at T3.16j" in p.stderr, (name, p.returncode, p.stderr)


def test_mistyped_value() -> None:
    for name, bad in (("KT_CPUINFER", "sixteen"), ("MEM_FRACTION_STATIC", "0.96x"),
                      ("DSPARK", "yes"), ("CUDA_GRAPH_BS", "1 two")):
        p = launcher([], DRY_RUN="1", **{name: bad})
        assert p.returncode == 2 and f"FAIL config: {name}=" in p.stderr, (name, p.returncode, p.stderr)


def test_reasoning_effort() -> None:
    """T3.53: an unknown tier (OpenAI's medium) or an out-of-range budget is refused at launch, not at server
    boot; a known tier or an int budget is forwarded as SGLANG_DSV41_REASONING_EFFORT."""
    for bad in ("medium", "0", "101", "High"):
        p = launcher([], DRY_RUN="1", REASONING_EFFORT=bad)
        assert p.returncode == 2 and f"REASONING_EFFORT={bad!r}" in p.stderr, (bad, p.returncode, p.stderr)
    for good in ("xhigh", "75"):
        p = launcher(["--print"], REASONING_EFFORT=good)
        assert p.returncode == 0 and f"SGLANG_DSV41_REASONING_EFFORT={good}" in p.stdout, (good, p.returncode, p.stderr)


def test_empty_disables() -> None:
    r = sc.resolve({"CUDA_GRAPH_BS": "", "MAX_TOTAL_TOKENS": ""})
    assert r["CUDA_GRAPH_BS"] == "" and r["MAX_TOTAL_TOKENS"] == ""
    assert "capture_bs=[derived<=4]" in sc.resolved_line(r) and "max_total_tokens=fraction-sized" in sc.resolved_line(r)
    r = sc.resolve({"MAX_RUNNING_REQUESTS": "1", "CONTEXT_LENGTH": "262144"})
    assert r["MAX_TOTAL_TOKENS"] == str(262144 + 16384)


def test_expert_map_knob() -> None:
    p = launcher(["--print"], PROFILE="qualified", KT_EXPERT_MAP="/tmp/some-map.json")
    assert p.returncode == 0, p.stderr
    line, cmd = p.stdout.splitlines()[:2]
    assert " expert_map=some-map.json " in line, line
    assert "-v /tmp/some-map.json:/expert-map.json:ro" in cmd and "--kt-expert-map /expert-map.json" in cmd, cmd
    default = (GOLDEN / "print-default.txt").read_text().splitlines()
    assert " expert_map=expert-map-el8-mix-219.json " in default[0], default[0]
    assert "-v <repo>/config/expert-map-el8-mix-219.json:/expert-map.json:ro" in default[1], default[1]
    assert (ROOT / "config/expert-map-el8-mix-219.json").is_file()
    p = launcher(["--print"], PROFILE="qualified", KT_EXPERT_MAP="")
    assert p.returncode == 0, p.stderr
    line, cmd = p.stdout.splitlines()[:2]
    assert " expert_map=positional " in line and "expert-map" not in cmd, (line, cmd)
    r = sc.resolve({"PROFILE": "qualified", "KT_EXPERT_MAP": ""})
    assert r["KT_EXPERT_MAP"] == "" and "expert_map=positional" in sc.resolved_line(r)


def test_host_thread_cpus() -> None:
    p = launcher(["--print"], HOST_THREAD_CPUS="100-103")
    assert p.returncode == 0, p.stderr
    line, cmd = p.stdout.splitlines()[:2]
    assert " host_thread_cpus=100-103 " in line and " overrides=[HOST_THREAD_CPUS]" in line, line
    assert "--entrypoint taskset " in cmd and "--entrypoint python3" not in cmd, cmd
    assert " dsv41-kt:recipe -c 100-103 python3 -m sglang.launch_server " in cmd, cmd
    default = (GOLDEN / "print-default.txt").read_text().splitlines()
    assert " host_thread_cpus=16-31 " in default[0] and " overrides=[]" in default[0], default[0]
    assert " dsv41-kt:recipe -c 16-31 python3 -m sglang.launch_server " in default[1], default[1]
    p = launcher(["--print"], HOST_THREAD_CPUS="")
    assert p.returncode == 0, p.stderr
    line, cmd = p.stdout.splitlines()[:2]
    assert " host_thread_cpus=floating " in line and " overrides=[HOST_THREAD_CPUS]" in line, line
    assert "--entrypoint python3 " in cmd and "taskset" not in cmd, cmd
    for bad in ("sixteen", "16-31,", "20-18", "16 31"):
        p = launcher([], DRY_RUN="1", HOST_THREAD_CPUS=bad)
        assert p.returncode == 2 and "FAIL config: HOST_THREAD_CPUS=" in p.stderr, (bad, p.returncode, p.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        for cpu in range(12):
            d = Path(tmp) / f"cpu{cpu}/topology"
            d.mkdir(parents=True)
            (d / "thread_siblings_list").write_text(f"{cpu - cpu % 2},{cpu - cpu % 2 + 1}\n")
        saved = sc.SYSFS_CPU
        sc.SYSFS_CPU = tmp
        try:
            assert sc.kt_worker_cpus(4) == {0, 2, 4, 6}
            assert sc.smt_siblings(4) == "1,3,5,7" and sc.smt_siblings(6) == "1,3,5,7,9,11"
            r = sc.resolve({"HOST_THREAD_CPUS": "auto", "KT_CPUINFER": "4"})
            assert r["HOST_THREAD_CPUS"] == "1,3,5,7", r["HOST_THREAD_CPUS"]
            sc.guards(r)
            try:
                sc.guards(sc.resolve({"HOST_THREAD_CPUS": "4-11", "KT_CPUINFER": "4"}))
            except sc.ConfigError as e:
                assert "overlaps kt-kernel's worker CPUs 4,6 " in str(e), e
            else:
                raise AssertionError("4-11 overlaps workers 4 and 6 and was not refused")
            sc.guards(sc.resolve({"HOST_THREAD_CPUS": "8-11", "KT_CPUINFER": "4"}))
            for cpu in range(12):
                (Path(tmp) / f"cpu{cpu}/topology/thread_siblings_list").write_text(f"{cpu}\n")
            for env in ({"HOST_THREAD_CPUS": "auto"}, {}):
                r = sc.resolve(env)
                assert r["HOST_THREAD_CPUS"] == "" and any("no SMT siblings" in w for w in sc.warnings(r)), env
            r = sc.resolve({"HOST_THREAD_CPUS": ""})
            assert not any("no SMT" in w for w in sc.warnings(r))
        finally:
            sc.SYSFS_CPU = saved


def test_diagnostic_forwarded() -> None:
    p = launcher(["--print"], PROFILE="developer", KT_TIMELINE="1", KT_TIMELINE_DIR="/tmp/tl",
                 SGLANG_BCG_DEBUG_SYNC="1", KT_NAN_PROBE_MIN_TOKENS="1")
    assert p.returncode == 0, p.stderr
    cmd = p.stdout.splitlines()[1]
    for kv in ("KT_TIMELINE=1", "KT_TIMELINE_DIR=/tmp/tl", "SGLANG_BCG_DEBUG_SYNC=1", "KT_NAN_PROBE_MIN_TOKENS=1"):
        assert f"-e {kv} " in cmd, (kv, cmd)
    assert cmd.index("SGLANG_DSV41_REJECT_NAN_ROWS=1") < cmd.index("KT_TIMELINE=1")
    default_cmd = (GOLDEN / "print-default.txt").read_text().splitlines()[1]
    assert "KT_TIMELINE" not in default_cmd and "KT_NAN_PROBE_MIN_TOKENS" not in default_cmd


def test_developer_only_knobs_in_the_environment() -> None:
    for env, needle in (({"ALLOW_UNTESTED_FIT": "1"}, "ALLOW_UNTESTED_FIT is unsafe"),
                        ({"KT_ALLOW_UNSAFE_DEFERRAL": "1"}, "KT_ALLOW_UNSAFE_DEFERRAL is unsafe"),
                        ({"ALLOW_UNKNOWN_KNOBS": "1", "KT_FOO": "1"}, "ALLOW_UNKNOWN_KNOBS is unsafe"),
                        ({"EXTRA_SERVER_ARGS": "--log-level debug"}, "EXTRA_SERVER_ARGS is an escape hatch"),
                        ({"KT_NAN_PROBE_MIN_TOKENS": "1"}, "KT_NAN_PROBE_MIN_TOKENS is a diagnostic"),
                        ({"KT_NAN_INJECT": "row=0,bs=1,step=3,layer=5"}, "KT_NAN_INJECT is a diagnostic"),
                        ({"KT_TIMELINE": "1"}, "KT_TIMELINE is a diagnostic")):
        try:
            sc.resolve(env)
        except sc.ConfigError as e:
            assert needle in str(e) and "PROFILE=developer" in str(e), (env, e)
        else:
            raise AssertionError(f"{env}: accepted under the qualified profile")
    r = sc.resolve({"ALLOW_UNTESTED_FIT": "0", "KT_TIMELINE": "0", "EXTRA_SERVER_ARGS": ""})
    assert r["PROFILE"] == "qualified" and r["PROFILE_OVERRIDES"] == "EXTRA_SERVER_ARGS ALLOW_UNTESTED_FIT KT_TIMELINE", r
    r = sc.resolve({"PROFILE": "developer", "ALLOW_UNTESTED_FIT": "1", "KT_NAN_PROBE_MIN_TOKENS": "1"})
    assert r["ALLOW_UNTESTED_FIT"] == "1" and r["KT_NAN_PROBE_MIN_TOKENS"] == "1"
    assert r["PROFILE_OVERRIDES"] == "KT_NAN_PROBE_MIN_TOKENS ALLOW_UNTESTED_FIT", r
    try:
        sc.resolve({"ALLOW_UNTESTED_FIT": "yes"})
    except sc.ConfigError as e:
        assert "PROFILE=developer" not in str(e) and "expected flag" in str(e), e
    else:
        raise AssertionError("mistyped flag accepted")


def test_guards_match_launcher_messages() -> None:
    for env, needle in (({"KT_MAX_DEFERRED": "5"}, "D>=5 fails the NLL gate"),
                        ({"CONTEXT_LENGTH": "524288", "MAX_RUNNING_REQUESTS": "2", "MEM_FRACTION_STATIC": "0.962"},
                         "Larger multi-slot pools were never run"),
                        ({"CONTEXT_LENGTH": "1048576", "MAX_RUNNING_REQUESTS": "1"},
                         "qualified at MEM_FRACTION_STATIC=0.962"),
                        ({"NGRAM": "1", "DSPARK": "1", "KT_NUM_GPU_EXPERTS": "208", "CONTEXT_LENGTH": "65536"},
                         "two speculative algorithms"),
                        ({"NGRAM": "1", "NGRAM_DRAFT_TOKENS": "13"}, "outside 2..12")):
        try:
            sc.guards(sc.resolve(env))
        except sc.ConfigError as e:
            assert needle in str(e), (env, e)
        else:
            raise AssertionError(f"{env} not refused")


def test_registry_declares_everything_launcher_uses() -> None:
    text = SERVE.read_text()
    for k in sc.REGISTRY:
        if k.removed:
            assert k.name not in text, f"removed knob {k.name} still in the launcher"
    for k in sc.REGISTRY:
        if k.sink == sc.CONTAINER_ENV:
            assert (k.container_name or k.name) in " ".join(sc.container_env(sc.resolve({})))
    assert "-e SGLANG_" not in text and '-e "KT_' not in text


def _profile(tmp: str, name: str, body: str) -> str:
    path = Path(tmp) / f"{name}.env"
    path.write_text(body)
    return str(path)


def test_profile_resolution_order() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = _profile(tmp, "exp", "# comment\n\nKT_NUM_GPU_EXPERTS=226\nCHUNKED_PREFILL_SIZE=4096\n"
                                 "MAX_RUNNING_REQUESTS='1'\nKT_EXPERT_MAP={repo}/config/expert-map-el8-mix-219.json\n")
        r = sc.resolve({"PROFILE": p, "MAX_RUNNING_REQUESTS": "2", "DRY_RUN": "1"})
        assert r["CHUNKED_PREFILL_SIZE"] == "4096" and r["MAX_RUNNING_REQUESTS"] == "2", r
        assert r["KT_CPUINFER"] == "16"
        assert r["KT_EXPERT_MAP"] == str(ROOT / "config/expert-map-el8-mix-219.json")
        assert r["PROFILE"] == p and r["PROFILE_OVERRIDES"] == "MAX_RUNNING_REQUESTS", r
        assert sc.resolved_line(r).endswith(f"profile={p} overrides=[MAX_RUNNING_REQUESTS]")
        q = launcher([], DRY_RUN="1", PROFILE=p, CONTEXT_LENGTH="262144", MAX_RUNNING_REQUESTS="1")
        assert q.returncode == 0 and q.stdout.rstrip().endswith(
            f"profile={p} overrides=[CONTEXT_LENGTH MAX_RUNNING_REQUESTS]"), (q.returncode, q.stdout, q.stderr)
        q = launcher([], DRY_RUN="1", PROFILE=p, CHUNKED_PREFILL_SIZE="8192")
        assert q.returncode == 2 and "KT_NUM_GPU_EXPERTS<=219" in q.stderr, (q.returncode, q.stderr)
    r = sc.resolve({})
    assert r["PROFILE"] == "qualified" and r["PROFILE_OVERRIDES"] == ""
    r = sc.resolve({"PROFILE": "developer"})
    assert r["PROFILE"] == "developer" and r["CHUNKED_PREFILL_SIZE"] == "8192"


def test_profile_refusals() -> None:
    cases = {
        "unknown key": ("KT_FOO=1\n", "KT_FOO is not a knob"),
        "removed knob": ("KT_B2_UVA_EXPERTS=1\n", "removed at T3.16j"),
        "mistyped value": ("KT_CPUINFER=sixteen\n", "KT_CPUINFER='sixteen': expected int"),
        "malformed line": ("export KT_CPUINFER=16\n", "expected KNOB=value"),
        "duplicate key": ("KT_CPUINFER=16\nKT_CPUINFER=14\n", "KT_CPUINFER set twice"),
        "profile sets PROFILE": ("PROFILE=qualified\n", "PROFILE cannot be set from a profile"),
        "unsafe knob outside developer": ("ALLOW_UNTESTED_FIT=1\n", "only PROFILE=developer (a file named developer.env) may carry it"),
        "escape hatch outside developer": ("EXTRA_SERVER_ARGS=--log-level debug\n", "only PROFILE=developer"),
        "diagnostic outside developer": ("KT_NAN_PROBE_MIN_TOKENS=1\n", "is a diagnostic; only PROFILE=developer"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, (body, needle) in cases.items():
            p = _profile(tmp, "bad", body)
            try:
                sc.resolve({"PROFILE": p})
            except sc.ConfigError as e:
                assert needle in str(e), (name, e)
            else:
                raise AssertionError(f"{name}: profile accepted")
        p = _profile(tmp, "developer", "ALLOW_UNTESTED_FIT=1\nEXTRA_SERVER_ARGS=--log-level debug\n")
        r = sc.resolve({"PROFILE": p})
        assert r["ALLOW_UNTESTED_FIT"] == "1" and r["EXTRA_SERVER_ARGS"] == "--log-level debug", r
    for env, needle in (({"PROFILE": "nope"}, "cannot read"), ({"PROFILE": ""}, "name a profile"),
                        ({"PROFILE_OVERRIDES": "x"}, "derived from the environment")):
        p = launcher([], DRY_RUN="1", **env)
        assert p.returncode == 2 and needle in p.stderr, (env, p.returncode, p.stderr)


def test_shipped_profiles_match_registry() -> None:
    names = sorted(p.stem for p in (ROOT / "config/profiles").glob("*.env"))
    assert names == ["adaptive", "developer", "qualified", "tp3"], names
    for name in names:
        assert sc.profile_drift(name) == [], (name, sc.profile_drift(name))
        prof = sc.load_profile(name)
        if name == "tp3":
            assert prof["TP3_MTP"] == "off"
            continue
        for knob in ("KT_NUM_GPU_EXPERTS", "KT_EXPERT_MAP", "KT_MAX_DEFERRED", "KT_CPUINFER", "CHUNKED_PREFILL_SIZE",
                     "CONTEXT_LENGTH", "MAX_RUNNING_REQUESTS", "MEM_FRACTION_STATIC", "KT_REJECT_NAN_ROWS"):
            assert knob in prof, (name, knob)
    with tempfile.TemporaryDirectory() as tmp:
        p = _profile(tmp, "drift", "KT_CPUINFER=14\n")
        assert sc.profile_drift(p) == ["KT_CPUINFER: profile='14' registry='16'"]
    cp = subprocess.run([sys.executable, str(ROOT / "scripts/serve_config.py"), "check-profiles"],
                        capture_output=True, text=True, check=False)
    assert cp.returncode == 0 and cp.stdout.startswith("ok profiles adaptive developer qualified"), (cp.stdout, cp.stderr)


def test_experiments_need_overlay_readers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        srt = Path(tmp) / 'python/sglang/srt'
        (srt / 'layers').mkdir(parents=True)
        name = 'SGLANG_DSV41_ENGRAM_ROW_CACHE_MB'
        (srt / 'environ.py').write_text(f'{name} = EnvInt(0)\n')
        reader = srt / 'layers/engram.py'
        reader.write_text(f'# envs.{name}.get()\n')
        for knob, value in [('ENGRAM_PACKED_DIR', tmp), ('ENGRAM_ROW_CACHE_MB', '8192'), ('ENGRAM_ADMISSION_PREFETCH', '1'),
                            ('BOUNDED_REPLAY_TAIL', '128'), ('DECODER_SWA_BOUNDED_REPLAY', '1'),
                            ('RUNTIME_EXPERT_MASK', '1'), ('RUNTIME_EXPERT_MASK_DIR', '/tmp/mask')]:
            p = launcher(['--print'], OVERLAY_DIR=tmp, **{knob: value})
            assert p.returncode == 2 and knob in p.stderr, (knob, p.stderr)
        reader.write_text('path = envs.SGLANG_DSV41_ENGRAM_PACKED_DIR.get()\n')
        p = launcher(['--print'], PROFILE='qualified', OVERLAY_DIR=tmp, ENGRAM_PACKED_DIR=tmp)
        assert p.returncode == 2 and 'manifest.json' in p.stderr, p.stderr
        reader.write_text(f'mb = envs.{name}.get()\n')
        p = launcher(['--print'], PROFILE='qualified', OVERLAY_DIR=tmp, ENGRAM_ROW_CACHE_MB='128')
        assert p.returncode == 0 and f'{name}=128' in p.stdout, p.stderr
        for env in [dict(ENGRAM_ROW_CACHE_MB='-1'), dict(ENGRAM_FILE_PREFETCH='sync', ENGRAM_ROW_CACHE_MB='128'),
                    dict(PROFILE='developer', EXTRA_DOCKER_ENV=f'{name}=128'),
                    dict(PROFILE='developer', EXTRA_SERVER_ARGS='--enable-decoder-swa-bounded-replay')]:
            assert launcher(['--print'], OVERLAY_DIR=tmp, **env).returncode == 2, env


def test_overlay_reads_declared() -> None:
    if not (OVERLAY / "python/sglang").is_dir():
        print(f"     overlay {OVERLAY} not found (set OVERLAY_DIR); overlay read check skipped")
        return
    missing = sc.undeclared_overlay_reads(OVERLAY)
    assert not missing, f"overlay reads env the registry does not declare: {sorted(missing)}"
    reads = sc.overlay_env_reads(OVERLAY)
    assert "KT_GPU_PREFILL_MIN_TOKENS" in reads and "KT_TIMELINE" in reads, sorted(reads)


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok   {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
