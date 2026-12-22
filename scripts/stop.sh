#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

names=()
hybrid="$(python3 "$ROOT/scripts/serve_config.py" endpoint 2>/dev/null | sed -n 's/^CONTAINER=//p')"
[[ -n "$hybrid" ]] || hybrid="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import serve_config as sc; print(sc.BY_NAME["CONTAINER_NAME"].default)' "$ROOT/scripts")"
names+=("$hybrid")
legacy="$(ENV_FILE="${ENV_FILE:-$ROOT/.env}" bash -c 'source "$1" >/dev/null 2>&1 && printf %s "$CONTAINER_NAME"' _ "$ROOT/scripts/load-env.sh")"
[[ -n "$legacy" && "$legacy" != "$hybrid" ]] && names+=("$legacy")

rc=0; removed=0
existing="$(docker ps -a --format '{{.Names}}')"
for name in "${names[@]}"; do
  grep -qx "$name" <<<"$existing" || continue
  if docker rm -f "$name" >/dev/null 2>&1 || { sleep 2; docker rm -f "$name" >/dev/null; }; then
    echo "removed $name"; removed=$((removed + 1))
  else
    echo "FAIL could not remove $name (twice); docker ps -a --filter name=$name" >&2; rc=1
  fi
done
[[ $removed -eq 0 && $rc -eq 0 ]] && echo "no container named ${names[*]}"
exit $rc
