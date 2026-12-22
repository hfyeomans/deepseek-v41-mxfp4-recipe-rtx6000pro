#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

usage() { echo 'Usage: scripts/stop.sh tp2|tp3|legacy' >&2; exit 2; }
recipe=${1:-}
(( $# <= 1 )) || usage
case "$recipe" in
  tp2|tp3|legacy) ;;
  '') [[ ! -e $ROOT/.env.tp2 && ! -e $ROOT/.env.tp3 ]] || usage ;;
  *) usage ;;
esac

# Old no-argument callers used the shared name and the legacy .env name.
names=()
if [[ $recipe != legacy ]]; then
  name=$(python3 "$ROOT/scripts/serve_config.py" endpoint "${recipe:-tp2}" | sed -n 's/^CONTAINER=//p') || exit 2
  names+=("$name")
fi
if [[ -z $recipe || $recipe == legacy ]]; then
  legacy=$(bash -c 'source "$1" && printf %s "$CONTAINER_NAME"' _ "$ROOT/scripts/legacy/load-env.sh") || exit 2
  [[ $legacy == "${names[0]:-}" ]] || names+=("$legacy")
fi

rc=0; removed=0
existing="$(docker ps -a --format '{{.Names}}')" || exit 1
for name in "${names[@]}"; do
  grep -Fqx -- "$name" <<<"$existing" || continue
  target=$name
  if [[ $recipe == tp2 || $recipe == tp3 ]]; then
    # Both recipes default to the same name. Pin the matching instance before removal.
    launch=$(docker inspect --type container -f '{{.Id}} {{.Path}} {{join .Args " "}}' "$name") || exit 1
    case "$recipe ${launch#* }" in
      'tp3 /usr/local/bin/flare run '*|'tp2 python3 -m sglang.launch_server '*|'tp2 taskset -c '*' python3 -m sglang.launch_server '*) ;;
      *) echo "FAIL $name does not match $recipe. Check docker ps -a." >&2; exit 2 ;;
    esac
    target=${launch%% *}
  fi
  if docker rm -f "$target" >/dev/null 2>&1 || { sleep 2; docker rm -f "$target" >/dev/null; }; then
    echo "removed $name"; removed=$((removed + 1))
  else
    echo "FAIL could not remove $name (twice); docker ps -a --filter name=$name" >&2; rc=1
  fi
done
[[ $removed -eq 0 && $rc -eq 0 ]] && echo "no container named ${names[*]}"
exit $rc
