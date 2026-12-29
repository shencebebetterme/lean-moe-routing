#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != "--ort" ]]; then
    printf '%s\n' 'Usage: scripts/check.sh [--ort]' >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Audit.lean
lake env lean -DwarningAsError=true tests/Examples.lean
lake env leanchecker Moe Cli Cli.Proof Cli.Parallel Main
"${PYTHON:-python3}" tests/check.py
"${PYTHON:-python3}" tests/parallel.py
if [[ ${1:-} == "--ort" ]]; then
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/onnx.json"; rmdir "$tmp"' EXIT
    "${PYTHON:-python3}" scripts/ort.py --export "$tmp/onnx.json"
    cmp "$tmp/onnx.json" examples/onnx.json
fi
