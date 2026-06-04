#!/usr/bin/env bash
# Run smoke_test_checkpoint.py against every converted CLOVER checkpoint under
# checkpoints/. Only files matching `clover_*.pth` are tested — baselines
# (reobj_*.pth, ffa_*.pth, wdisi_*.pth) have different architectures and don't
# need this smoke test.
#
# Run inside the container (or any env where `pip install -e .` has run and
# DINOv2 weights are present), since the smoke test instantiates the full
# CLOVER_Net.
#
# Usage:
#   ./scripts/batch_smoke_test.sh                 # CPU
#   ./scripts/batch_smoke_test.sh --device cuda   # GPU
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CKPT_DIR="$REPO_ROOT/checkpoints"

shopt -s nullglob globstar
ckpts=("$CKPT_DIR"/**/clover_*.pth)
shopt -u nullglob globstar

if (( ${#ckpts[@]} == 0 )); then
    echo "No clover_*.pth files found in $CKPT_DIR — run scripts/batch_convert.sh first."
    exit 1
fi

passed=0
failed=0
failures=()

for ckpt in "${ckpts[@]}"; do
    echo
    echo "================================================================"
    echo ">>> $(basename "$ckpt")"
    echo "================================================================"
    if python "$SCRIPT_DIR/smoke_test_checkpoint.py" --checkpoint "$ckpt" "$@"; then
        passed=$((passed + 1))
    else
        failures+=("$(basename "$ckpt")")
        failed=$((failed + 1))
    fi
done

echo
echo "================================================================"
echo ">>> Summary: $passed passed, $failed failed"
if (( failed > 0 )); then
    for f in "${failures[@]}"; do
        echo "    - $f"
    done
    exit 1
fi
