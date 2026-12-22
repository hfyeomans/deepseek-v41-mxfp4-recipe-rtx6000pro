#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
scripts="$ROOT/scripts"
tests="$scripts/tests"

for f in "$scripts"/*.sh "$scripts"/legacy/*.sh "$tests"/*.sh; do bash -n "$f"; done
python3 -m py_compile "$scripts"/*.py "$tests"/*.py
python3 -m json.tool "$ROOT/examples/openai-request.json" >/dev/null
for f in "$ROOT"/evidence/*.json; do python3 -m json.tool "$f" >/dev/null; done

"$scripts/legacy/test-load-env.sh"
for f in "$tests"/test_{checkpoint_budget,feasibility_calc,openai_client}.py \
         "$tests"/test_{humaneval,gsm8k,wait_ready,disconnect_abort,packed_engram,nll_stats}.py \
         "$tests"/test_{trace_prefix_memory,step_profile,summarize_power,tp3_prefill,agent_sessions}.py; do
  python3 "$f"
done

# Only tests requiring a local image or overlay may skip with exit 3.
optional_check() {
  local rc=0
  "$@" || rc=$?
  if (( rc != 0 && rc != 3 )); then
    echo "FAIL ${2##*/} (exit $rc)" >&2
    exit 1
  fi
}

for f in "$tests"/run-kt-{buffer,contract,deferral,provider}-tests.sh \
         "$tests"/run-kt-parity-check.sh "$tests"/run-sm120-split-seal-tests.sh \
         "$tests"/run-kt-{timeline,runtime,nan-inject,remap,prefill}-tests.sh; do
  optional_check bash "$f"
done

bash "$tests/test-serve-config.sh"
python3 "$tests/test_serve_config.py"
python3 "$scripts/serve_config.py" check-profiles
if ! diff -q <(python3 "$ROOT/scripts/serve_config.py" markdown) <(sed -n '/<!-- generated: python3 scripts\/serve_config.py markdown -->/,$p' "$ROOT/docs/CONFIG.md" | tail -n +2) >/dev/null; then
  echo "FAIL docs/CONFIG.md is stale: regenerate the table with python3 scripts/serve_config.py markdown"; exit 1
fi
optional_check bash "$tests/check-sglang-patch-series.sh"
python3 "$tests/test_evidence_manifest.py"
python3 "$scripts/evidence_manifest.py" check-evidence "$ROOT/evidence"
python3 "$tests/test_benchmarks_headline.py"
python3 "$scripts/benchmarks_headline.py" check
optional_check python3 "$tests/test_dspark_overlap_gate.py"

# The verdict in README must match the calculator: 2 GPUs must not fit GPU-resident (rc 3 exactly: a crash or a
# missing budget file is not a "does not fit" verdict, R9), but must fit the hybrid with NVMe Engram.
rc=0; python3 "$ROOT/scripts/feasibility-calc.py" "$ROOT/evidence/budget-upstream-bf16fp8.json" --gpus 2 --layout engram-host >/dev/null || rc=$?
if [[ $rc -eq 0 ]]; then echo 'FAIL calculator says 2 GPUs fit; README verdict is stale'; exit 1; fi
if [[ $rc -ne 3 ]]; then echo "FAIL feasibility-calc.py did not run (exit $rc); the README verdict is unverified"; exit 1; fi
if ! python3 "$ROOT/scripts/feasibility-calc.py" "$ROOT/evidence/budget-upstream-bf16fp8.json" --gpus 2 --layout hybrid-cpu --engram nvme >/dev/null; then
  echo 'FAIL calculator says the 2-GPU hybrid does not fit; README verdict is stale'; exit 1
fi
if command -v shellcheck >/dev/null; then shellcheck -x -P "$ROOT" "$scripts"/*.sh "$scripts"/legacy/*.sh; else echo 'shellcheck not installed; skipped'; fi
python3 - "$ROOT" <<'PY'
from pathlib import Path
import hashlib, re, subprocess, sys
root = Path(sys.argv[1])
required = [
    'README.md', 'ATTRIBUTIONS.md', 'THIRD_PARTY_NOTICES.md', 'PROVENANCE.md', 'CONTRIBUTING.md',
    'NOTICE', 'LICENSE', 'THIRD_PARTY_LICENSES/DeepSeek-V4.1-Flash-MIT.txt',
    'docs/FEASIBILITY.md', 'docs/HARDWARE.md', 'docs/BENCHMARKS.md', 'docs/TROUBLESHOOTING.md', 'docs/LEARNING.md',
    'plan/README.md', 'plan/EXPERIMENTS.md', 'plan/TASKS.md', 'plan/RESEARCH.md', 'plan/ROADMAP.md',
    'evidence/budget-upstream-bf16fp8.json', 'evidence/hardware-inventory.json',
]
for name in required:
    if not (root / name).is_file():
        raise SystemExit(f'missing {name}')
lic = root / 'THIRD_PARTY_LICENSES/DeepSeek-V4.1-Flash-MIT.txt'
if hashlib.sha256(lic.read_bytes()).hexdigest() != 'f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040':
    raise SystemExit('DeepSeek MIT license hash mismatch')
build = (root / 'config/Dockerfile.dsv41-kt').read_text()
pin = re.search(r'--hash=sha256:([0-9a-f]{64})\b', build)
if not pin or '--require-hashes' not in build or pin[1] not in (root / 'PROVENANCE.md').read_text():
    raise SystemExit('Pin the kt-kernel wheel in the TP2 build and PROVENANCE.md')
git_tree = (root / '.git').exists()
if git_tree:
    staged = subprocess.check_output(['git', '-C', str(root), 'ls-files', '--stage', 'scripts'], text=True)
    for line in staged.splitlines():
        mode, _, _, path = line.split(maxsplit=3)
        if path.endswith(('.sh', '.py')) and path != 'scripts/openai_client.py' and mode != '100755':
            raise SystemExit(f'script is not executable in Git: {path} ({mode})')
patterns = [
    re.compile(r'gh[pousr]_[A-Za-z0-9_]{20,}'),
    re.compile(r'hf_[A-Za-z0-9]{30,}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
    re.compile(r'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----'),
    re.compile(r'/(?:home|media)/[A-Za-z0-9._-]+/'),
    re.compile(r'\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b'),
    re.compile(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{8,}'),
    re.compile(r'\b0000:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b'),
    re.compile(r'"serial"|Serial Number: [A-Z0-9]{6,}'),
]
if git_tree:
    files = subprocess.check_output(['git', '-C', str(root), 'ls-files'], text=True).splitlines()
    scan = [root / p for p in files]
else:
    scan = [p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts]
for path in scan:
    if not path.is_file() or path.suffix in {'.png', '.jpg'} or path == root / 'scripts' / 'ci.sh':
        continue  # the scanner's own pattern list would match itself
    text = path.read_text(errors='ignore')
    for pattern in patterns:
        for m in pattern.finditer(text):
            raise SystemExit(f'possible identifier or secret in {path.relative_to(root)}: {pattern.pattern} -> {m.group(0)[:40]}')
print('repository checks passed')
PY
