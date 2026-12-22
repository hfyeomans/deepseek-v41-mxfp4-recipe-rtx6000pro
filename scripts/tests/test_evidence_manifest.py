#!/usr/bin/env python3
"""Tests for the immutable evidence manifests (T3.19f). Pure Python: collectors are injected, no
docker/git/HSMP/nvidia-smi is touched, everything lands in a temp dir.

Wrong implementations these are written against:
  - hashing a non-canonical dump (key order, whitespace) so a re-serialised manifest "fails"
    verify, or hashing only some fields so an edit to `config` keeps verifying
    -> test_hash_round_trip_and_tamper.
  - a collector failure aborting the launcher (the manifest must still be written on a box
    without docker/HSMP) or silently dropping the field -> test_collect_records_failures_as_null.
  - storing /home/<name> paths (ci.sh identifier scan rejects them) -> test_collect_tildes_paths.
  - stamping a report with the hash but not copying the manifest beside it, or letting a second
    serve's evidence overwrite a directory's manifest.json -> test_stamp_sibling_rules.
  - a stale manifest (launcher restarted by hand) stamped silently, or a manifest whose container
    can no longer be inspected (docker rm -f, then a hand-started server) stamped as if it matched
    -> test_stamp_container_check.
  - `EVIDENCE_MANIFEST=none` written as if it had a manifest -> test_stamp_none_is_explicit.
  - check_evidence rejecting every pre-cut-over file, or accepting a tampered sibling
    -> test_check_evidence.
  - a script that benches a served endpoint writing its report without a stamp (verify.py did
    this until T3.34, so every needles result read as pre-cut-over) -> test_served_scripts_stamp.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("evidence_manifest", HERE.parent / "evidence_manifest.py")
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)

FIXED_NOW = 1_790_000_000.0  # 2026-09-21T...Z, any fixed instant


def fake_collectors(**overrides):
    c = {
        "boot_id": lambda: "test-boot",
        "git_state": lambda repo: {"sha": "a" * 40, "short": "aaaaaaaa", "branch": "main", "dirty": False, "dir": str(repo)},
        "docker_image_id": lambda tag: "sha256:" + "1" * 64,
        "docker_container": lambda name: {"name": name, "id": "c" * 64, "created": "2026-10-08T00:00:00Z", "image_id": "sha256:" + "1" * 64},
        "gpu_state": lambda: [{"index": 0, "name": "gpu", "power_limit_w": 325.0, "driver": "x", "memory_total_mib": 1}],
        "hsmp_sample": lambda: {"fclk_mhz": 2100, "mclk_mhz": 3200},
        "meminfo": lambda: {"MemTotal": 1, "SwapUsed": 0},
        "pressure": lambda: {"io": "x"},
        "engram_residency": lambda cfg: [{"shard": "s", "resident_bytes": 1, "size_bytes": 2, "resident_pct": 50.0}],
    }
    c.update(overrides)
    return c


def base_env(home: str) -> dict:
    return {"HOME": home, "HF_MODEL_DIR": f"{home}/hf", "OVERLAY_DIR": f"{home}/overlay"}


def make_manifest(home: str, container: str | None = "dsv41-kt", **overrides) -> dict:
    return em.finalize(em.collect(base_env(home), container=container, collectors=fake_collectors(**overrides),
                                  now=lambda: FIXED_NOW, recipe_dir=pathlib.Path(home) / "recipe"))


def test_smoke_uses_launch_pair_not_idle_card():
    with tempfile.TemporaryDirectory() as home:
        env = {**base_env(home), "TP_GPU_IDS": "0,2"}
        cards = [{"index": i} for i in range(3)]
        m = em.finalize(em.collect(env, collectors=fake_collectors(gpu_state=lambda: cards)))
        assert [g["index"] for g in m["gpus"]] == [0, 2]
        assert 'MF_TP_GPU_IDS="0,2"' in em.serve_shape_lines(m)


def test_tp3_manifest_identifies_the_export_not_the_sglang_checkout():
    with tempfile.TemporaryDirectory() as home:
        env = {"HOME": home, "PORT": "8812"}
        cards = [{"index": i} for i in range(4)]
        cfg = em.serve_config.resolve(env, recipe="tp3")
        assert cfg["TP3_DIR"].startswith(home + "/")
        root = pathlib.Path(cfg["TP3_DIR"])
        root.mkdir(parents=True)
        pins = dict(core_id="d" * 64, image="sha256:" + "1" * 64, sha256={"flare": "b" * 64})
        (root / "install.json").write_text(json.dumps(pins))
        m = em.finalize(em.collect(env, container="dsv41-kt", recipe="tp3", collectors=fake_collectors(gpu_state=lambda: cards)))
        assert em.verify(m) and m["errors"] == []
        assert [g["index"] for g in m["gpus"]] == [0, 1, 2]
        assert m["overlay"] is None and m["hyperflare"] == pins
        summary = em.summary(m)
        assert pins["core_id"][:12] in summary and pins["sha256"]["flare"][:12] in summary
        assert "overlay" not in summary
        assert m["config"]["PROFILE"] == "tp3" and m["config"]["PORT"] == "8812"
        assert "KT_NUM_GPU_EXPERTS" not in m["config"] and "DRY_RUN" not in m["config"]
        assert m["config"]["MAX_TOTAL_TOKENS"] == "1114112" and "hyperflare" in m["resolved_line"]
        assert home not in json.dumps(m)
        assert m["config"]["TP3_MTP"] == "off"
        other = root.with_name("tp3-adaptive")
        other.mkdir()
        (other / "install.json").write_text(json.dumps({**pins, "mtp": "adaptive", "core_id": "e" * 64}))
        draft = em.collect({**env, "TP3_MTP": "adaptive"}, recipe="tp3", collectors=fake_collectors())
        assert draft["hyperflare"]["core_id"] == "e" * 64 and draft["config"]["TP3_MTP"] == "adaptive"
        assert "drafts=adaptive" in draft["resolved_line"]


def test_hash_round_trip_and_tamper():
    with tempfile.TemporaryDirectory() as home:
        m = make_manifest(home)
        assert em.verify(m)
        assert m.get('boot_id') == 'test-boot'
        assert not em.verify({**m, 'boot_id': 'another-boot'})
        # key order and whitespace must not matter: a re-serialised manifest still verifies
        reordered = json.loads(json.dumps(dict(sorted(m.items(), reverse=True)), separators=(",", ":")))
        assert em.verify(reordered)
        # every other field is covered by the hash
        for key in ("config", "box", "bios", "written_utc", "errors"):
            t = json.loads(json.dumps(m))
            t[key] = {"edited": True} if key != "written_utc" else "1999-01-01T00:00:00Z"
            assert not em.verify(t), key
        # write/load: load refuses a tampered file
        d = pathlib.Path(home) / "mf"
        p = em.write(em.collect(base_env(home), container="dsv41-kt", collectors=fake_collectors(), now=lambda: FIXED_NOW,
                                recipe_dir=pathlib.Path(home)), d, "dsv41-kt")
        assert p.name.endswith("-dsv41-kt.json") and (d / "current.json").read_text() == p.read_text()
        assert em.load(p)["content_hash"] == m["content_hash"] or True  # dirs differ; just must load
        body = json.loads(p.read_text())
        body["config"]["EXPERTS_GPU"] = "999"
        p.write_text(json.dumps(body))
        try:
            em.load(p)
            raise AssertionError("tampered manifest loaded")
        except em.ManifestError:
            pass


def test_collect_records_failures_as_null():
    def boom(*a):
        raise RuntimeError("no docker here")

    with tempfile.TemporaryDirectory() as home:
        m = make_manifest(home, docker_image_id=boom, hsmp_sample=boom, engram_residency=boom, gpu_state=boom)
        assert m["image"]["id"] is None and m["bios"]["hsmp"] is None and m["gpus"] is None
        assert m["box"]["engram_residency"] is None
        assert sorted(e.split(":")[0] for e in m["errors"]) == ["engram", "gpus", "hsmp", "image"]
        assert all("no docker here" in e for e in m["errors"])
        assert em.verify(m)
        # a run without a container records that, not an error
        assert make_manifest(home, container=None)["container"] is None
        assert make_manifest(home, container=None)["errors"] == []


def test_collect_tildes_paths():
    with tempfile.TemporaryDirectory() as home:
        m = make_manifest(home)
        text = json.dumps(m)
        assert home not in text, "a $HOME path leaked into the manifest"
        assert m["config"]["HF_MODEL_DIR"] == "~/hf" and m["config"]["OVERLAY_DIR"] == "~/overlay"
        assert m["recipe"]["dir"] == "~/recipe" and m["overlay"]["dir"] == "~/overlay"
        assert m["config"]["BIOS_SLOT"] == "3" and m["bios"]["slot_declared"] == "3"
        assert "MANIFEST_DIR" in m["config"] and "experts gpu=" in m["resolved_line"]
        # $HOME embedded in a knob value (E35 EXTRA_DOCKER_ARGS), not only as a string prefix.
        # EXTRA_DOCKER_ARGS is an escape hatch, so since T3.24b such a serve runs as PROFILE=developer.
        env = {**base_env(home), "PROFILE": "developer",
               "EXTRA_DOCKER_ARGS": f"-v {home}/overlay/x.py:/sgl/x.py:ro -v {home}/y:/y:ro"}
        m = em.collect(env, container=None, collectors=fake_collectors(), now=lambda: FIXED_NOW,
                       recipe_dir=pathlib.Path(home) / "recipe")
        assert home not in json.dumps(m), "a $HOME path inside a knob value leaked into the manifest"
        assert m["config"]["EXTRA_DOCKER_ARGS"] == "-v ~/overlay/x.py:/sgl/x.py:ro -v ~/y:/y:ro"
        assert m["config"]["PROFILE"] == "developer" and "profile=developer" in m["resolved_line"]


def test_rescrub_leaked_manifest():
    """A manifest written by the prefix-only scrubber: rescrub fixes the value, keeps the manifest
    verifying, records the old hash, and re-stamps every sibling in place (formatting untouched)."""
    with tempfile.TemporaryDirectory() as home:
        d = pathlib.Path(home) / "run"
        d.mkdir()
        m = make_manifest(home)
        m["config"]["EXTRA_DOCKER_ARGS"] = f"-v {home}/overlay/x.py:/sgl/x.py:ro"
        m = em.finalize(m)  # a leaked but validly hashed manifest, as the old writer produced
        old = m["content_hash"]
        (d / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        a = d / "a.json"
        a.write_text(json.dumps({"tps": 1, "evidence": {"tool": "t", "recorded_utc": "x", "manifest_hash": old}}, indent=2) + "\n")
        b = d / "b.json"  # stamped with another hash: left alone
        b.write_text(json.dumps({"evidence": {"tool": "t", "recorded_utc": "x", "manifest_hash": "f" * 64}}))
        (d / "corpus").mkdir()  # R35: a nested run with its own (equally leaked) manifest copy
        (d / "corpus" / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        c = d / "corpus" / "pooled.json"
        c.write_text(json.dumps({"evidence": {"tool": "t", "recorded_utc": "x", "manifest_hash": old}}))
        got_old, new, files = em.rescrub(d, home)
        assert got_old == old and new != old and files == [a, c]
        assert json.loads(c.read_text())["evidence"]["manifest_hash"] == new
        assert em.load(d / "corpus" / "manifest.json")["content_hash"] == new
        nm = em.load(d / "manifest.json")
        assert nm["rescrubbed_from"] == old and home not in json.dumps(nm)
        assert nm["config"]["EXTRA_DOCKER_ARGS"] == "-v ~/overlay/x.py:/sgl/x.py:ro"
        assert json.loads(a.read_text())["evidence"]["manifest_hash"] == new and a.read_text().endswith("}\n")
        assert "  \"tps\": 1" in a.read_text()  # indent=2 preserved
        assert json.loads(b.read_text())["evidence"]["manifest_hash"] == "f" * 64
        problems = em.check_evidence(d.parent)
        assert [p for p in problems if "b.json" not in p] == [], problems  # only the deliberately foreign b.json
        # idempotent
        assert em.rescrub(d, home)[:2] == (new, new)


def _write_manifest(home: str, **overrides) -> tuple[pathlib.Path, dict]:
    d = pathlib.Path(home) / "mf"
    d.mkdir(exist_ok=True)
    m = make_manifest(home, **overrides)
    p = d / "current.json"
    p.write_text(json.dumps(m))
    return p, m


def test_stamp_sibling_rules():
    with tempfile.TemporaryDirectory() as home:
        p, m = _write_manifest(home)
        env = {**base_env(home), "EVIDENCE_MANIFEST": str(p)}
        live = lambda name: "c" * 64  # noqa: E731
        out = pathlib.Path(home) / "evidence/run/a.json"
        r = em.stamp({"x": 1}, out, "t.py", env=env, container_id=live, now=lambda: FIXED_NOW)
        ev = r["evidence"]
        assert ev["manifest_hash"] == m["content_hash"] and ev["container_check"] == "match"
        assert ev["tool"] == "t.py" and ev["manifest_file"] == "manifest.json" and "allowed_stale" not in ev
        sibling = out.parent / "manifest.json"
        assert em.load(sibling)["content_hash"] == m["content_hash"]
        # same manifest again in the same dir: fine (second tool of the same serve)
        em.stamp({}, out.parent / "b.json", "u.py", env=env, container_id=live, now=lambda: FIXED_NOW)
        # a different serve's manifest into the same dir: refused, sibling untouched
        p2, m2 = _write_manifest(home, hsmp_sample=lambda: {"fclk_mhz": 2000})
        assert m2["content_hash"] != m["content_hash"]
        try:
            em.stamp({}, out.parent / "c.json", "v.py", env={**env, "EVIDENCE_MANIFEST": str(p2)}, container_id=live,
                     now=lambda: FIXED_NOW)
            raise AssertionError("second manifest accepted into the same evidence dir")
        except em.ManifestError:
            pass
        assert em.load(sibling)["content_hash"] == m["content_hash"]
        # default lookup goes through MANIFEST_DIR; a missing file is an error with guidance, not a silent null stamp
        try:
            em.stamp({}, out, "t.py", env={**base_env(home), "MANIFEST_DIR": f"{home}/nowhere"}, container_id=live)
            raise AssertionError("missing manifest stamped")
        except em.ManifestError as e:
            assert "EVIDENCE_MANIFEST=none" in str(e)


def test_stamp_container_check():
    with tempfile.TemporaryDirectory() as home:
        p, m = _write_manifest(home)
        env = {**base_env(home), "EVIDENCE_MANIFEST": str(p)}
        out = pathlib.Path(home) / "ev/a.json"
        stale = lambda name: "d" * 64  # noqa: E731
        try:
            em.stamp({}, out, "t.py", env=env, container_id=stale)
            raise AssertionError("stale container stamped without ALLOW_STALE")
        except em.ManifestError as e:
            assert "ALLOW_STALE" in str(e)
        assert not (out.parent / "manifest.json").exists(), "refused stamp must not leave a sibling"
        r = em.stamp({}, out, "t.py", env={**env, "EVIDENCE_MANIFEST_ALLOW_STALE": "1"}, container_id=stale)
        assert r["evidence"]["container_check"] == "stale" and r["evidence"]["allowed_stale"] is True

        def gone(name):
            raise RuntimeError("docker: no such container")

        # R15: an uninspectable container is refused like a stale one, and opting in records it
        try:
            em.stamp({}, out, "t.py", env=env, container_id=gone)
            raise AssertionError("uninspectable container stamped without ALLOW_STALE")
        except em.ManifestError as e:
            assert "cannot be inspected" in str(e) and "ALLOW_STALE" in str(e)
        r = em.stamp({}, out, "t.py", env={**env, "EVIDENCE_MANIFEST_ALLOW_STALE": "1"}, container_id=gone)
        assert r["evidence"]["container_check"].startswith("unavailable") and r["evidence"]["allowed_stale"] is True
        # a manifest written without a container (bench against a hand-run server) skips the check
        p0, _ = _write_manifest(home, container=None)
        r = em.stamp({}, pathlib.Path(home) / "ev0/a.json", "t.py", env={**env, "EVIDENCE_MANIFEST": str(p0)},
                     container_id=stale)
        assert r["evidence"]["container_check"] == "skipped" and r["evidence"]["container_id"] is None


def test_stamp_none_is_explicit():
    with tempfile.TemporaryDirectory() as home:
        out = pathlib.Path(home) / "ev/a.json"
        r = em.stamp({}, out, "t.py", env={**base_env(home), "EVIDENCE_MANIFEST": "none"}, now=lambda: FIXED_NOW)
        assert r["evidence"]["manifest_hash"] is None and r["evidence"]["unmanifested"] == "EVIDENCE_MANIFEST=none"
        assert "recorded_utc" in r["evidence"] and not (out.parent / "manifest.json").exists()


def test_check_evidence():
    with tempfile.TemporaryDirectory() as home:
        root = pathlib.Path(home) / "evidence"
        p, m = _write_manifest(home)
        env = {**base_env(home), "EVIDENCE_MANIFEST": str(p)}
        live = lambda name: "c" * 64  # noqa: E731
        # legacy file (no `evidence` key) and a non-dict JSON: exempt
        (root / "old").mkdir(parents=True)
        (root / "old/run.json").write_text(json.dumps({"tps": 40.3}))
        (root / "old/list.json").write_text("[1, 2]")
        # stamped + sibling
        good = root / "good/a.json"
        r = em.stamp({"tps": 1}, good, "t.py", env=env, container_id=live)
        good.write_text(json.dumps(r))
        # explicitly unmanifested
        (root / "none").mkdir()
        rn = em.stamp({}, root / "none/a.json", "t.py", env={**env, "EVIDENCE_MANIFEST": "none"})
        (root / "none/a.json").write_text(json.dumps(rn))
        assert em.check_evidence(root) == []

        # null hash with no reason
        bad = json.loads(json.dumps(rn))
        del bad["evidence"]["unmanifested"]
        (root / "none/b.json").write_text(json.dumps(bad))
        # stamped but sibling missing
        (root / "orphan").mkdir()
        (root / "orphan/a.json").write_text(json.dumps(r))
        # sibling tampered after the fact
        (root / "tamper").mkdir()
        (root / "tamper/a.json").write_text(json.dumps(r))
        t = json.loads((good.parent / "manifest.json").read_text())
        t["config"]["EXPERTS_GPU"] = "1"
        (root / "tamper/manifest.json").write_text(json.dumps(t))
        # stamped with a hash that is not the (valid) sibling's
        (root / "mismatch").mkdir()
        (root / "mismatch/manifest.json").write_text(json.dumps(make_manifest(home, hsmp_sample=lambda: None)))
        (root / "mismatch/a.json").write_text(json.dumps(r))
        # R15: a post-cut-over stamp whose container check was "unavailable" without allowed_stale
        # (hand-edited, or written by the pre-T3.43b stamp); the same before the cut-over is exempt,
        # as is one that opted in
        (root / "unverified").mkdir()
        u = json.loads(json.dumps(r)); u["evidence"]["container_check"] = "unavailable: RuntimeError"
        u["evidence"]["recorded_utc"] = "2026-10-12T00:00:00Z"
        (root / "unverified/a.json").write_text(json.dumps(u))
        (root / "unverified/manifest.json").write_text((good.parent / "manifest.json").read_text())
        old_u = json.loads(json.dumps(u)); old_u["evidence"]["recorded_utc"] = "2026-10-11T23:59:59Z"
        (root / "unverified/old.json").write_text(json.dumps(old_u))
        opted = json.loads(json.dumps(u)); opted["evidence"]["allowed_stale"] = True
        (root / "unverified/opted.json").write_text(json.dumps(opted))
        problems = em.check_evidence(root)
        hit = {k for k in ("none/b.json", "orphan/a.json", "tamper/manifest.json", "mismatch/a.json", "unverified/a.json")
               if any(k in s for s in problems)}
        assert hit == {"none/b.json", "orphan/a.json", "tamper/manifest.json", "mismatch/a.json", "unverified/a.json"}, problems
        assert not any("good" in s or "old" in s or "opted" in s for s in problems), problems


def test_served_scripts_stamp():
    """Census: every scripts/*.py that talks to the served endpoint (imports openai_client or posts
    to /generate) and writes a JSON report must call stamp_or_exit before each write. Exempt:
    wait-ready.py and test-openai-client.py (no report)."""
    scripts = HERE.parent
    served = [p for p in sorted(scripts.glob("*.py"))
              if ("from openai_client import" in p.read_text() or "/generate\"" in p.read_text())]
    writers = {}
    for p in served:
        lines = p.read_text().splitlines()
        writes = [i for i, l in enumerate(lines) if "write_text(json.dumps(" in l]
        if writes:
            writers[p.name] = (lines, writes)
    expected = {"bench-decode.py", "bench-prefill.py", "nll-score.py", "stress-kv-full.py",
                "trace-prefix-memory.py", "verify-batch-consistency.py", "verify.py"}
    assert expected <= set(writers), sorted(set(writers) ^ expected)
    for name, (lines, writes) in sorted(writers.items()):
        src = "\n".join(lines)
        assert "from evidence_manifest import" in src and "stamp_or_exit" in src, f"{name}: no stamp import"
        for i in writes:
            window = "\n".join(lines[max(0, i - 3):i])
            assert "stamp_or_exit(" in window, f"{name}:{i + 1} writes a report without stamp_or_exit just above it"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"ok: {len(fns)} evidence-manifest tests")
    sys.exit(0)
