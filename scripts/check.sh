#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
ort=false
gloo=false
for option in "$@"; do
    case "$option" in
        --ort) ort=true ;;
        --gloo) gloo=true ;;
        *) printf '%s\n' 'Usage: scripts/check.sh [--ort] [--gloo]' >&2; exit 2 ;;
    esac
done
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Audit.lean
lake env lean -DwarningAsError=true tests/Examples.lean
lake env leanchecker Moe Cli Cli.Proof Cli.Parallel Main
"${PYTHON:-python3}" tests/check.py
"${PYTHON:-python3}" tests/parallel.py
"${PYTHON:-python3}" -S tests/workers.py
if "$ort" || "$gloo"; then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
fi
if "$ort"; then
    "${PYTHON:-python3}" scripts/ort.py --export "$tmp/onnx.json"
    cmp "$tmp/onnx.json" examples/onnx.json
fi
if "$gloo"; then
    GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
        "${PYTHON:-python3}" scripts/gloo.py --export "$tmp"
    GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
        "${PYTHON:-python3}" scripts/capture_workers.py --export "$tmp" --extended
    for sample in examples/ep*.json examples/workers*.json examples/extended/redistributed.json; do
        cmp "$sample" "$tmp/${sample##*/}"
    done
fi
