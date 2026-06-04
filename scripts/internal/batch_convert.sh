#!/usr/bin/env bash
# Stage every dev-repo checkpoint listed below into checkpoints/ in the format
# this repo's `load_model` expects.
#
# Two modes:
#   convert  - run scripts/convert_dev_checkpoint.py to drop the legacy CLOVER
#              style branch and rename content_mlp -> content_head. Used for
#              CLOVER checkpoints from the SelaConVitAdlAuxContPred(F2) family.
#   copy     - plain `cp`. Used for baselines (ReObj, WDISI) — their dev .pth
#              files load directly into the public nets via the permissive
#              load_model in src/utils/misc.py, no transformation needed.
#
# Usage:
#   ./scripts/batch_convert.sh                   # stage all entries
#   ./scripts/batch_convert.sh --dry-run         # show what would happen,
#                                                # no writes (convert mode
#                                                # still runs its dry-run
#                                                # logic; copy mode reports
#                                                # the cp it would do)
#
# Where to run:
#   - Baseline "copy" entries are pure file ops; the host shell works fine.
#   - CLOVER "convert" entries need PyTorch. If your host doesn't have torch,
#     either install it in a venv that's on $PATH when you invoke this script,
#     or add `-v /robodata:/robodata:ro` to run_docker.sh and run this script
#     inside the container.
#
# After all entries stage successfully, smoke-test the CLOVER ones in the
# container:
#   ./scripts/batch_smoke_test.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$REPO_ROOT/checkpoints"

# Format: "<output_relpath>|<mode>|<absolute_input_path>"
#   output_relpath: path under checkpoints/, possibly with subdirs. Mirrors the
#                   layout the released Google Drive folder uses (organized
#                   by training dataset and split).
#   mode:           convert | copy
#   input_path:     dev-repo .pth file
CHECKPOINTS=(
    # ---- CODa / sequence-based split ----
    # CLOVER (architectural surgery — drops style branch, renames content_mlp)
    # NB: the original 2024-12-16_18-43-39 timestamp dir was reorganized in June
    # 2025; the pinned epoch-92 checkpoint now lives under maybe_backup_checkpoint/.
    "CODa/sequence/clover_coda_sequence.pth|convert|/robodata/aaadkins/object-identification/results/CODa_models/SelaConVitAdlAuxContPredF2_CODa_sequence2_contr_only_bsz40_SGD_lr0.001/maybe_backup_checkpoint/ckpt_epoch_92.pth"
    # ReObj baseline (direct copy — trainable, envelope already loads via
    # permissive load_model; load_state_dict reported 324/324 keys strict)
    "CODa/sequence/reobj_coda_sequence.pth|copy|/robodata/aaadkins/object-identification/results/CODa_models/ReObj_CODa_sequence2_bsz48_SGD_lr0.01/2024-12-06_03-59-42/ckpt_epoch_20.pth"
    # WDISI baseline (same situation as ReObj — 156/156 keys strict)
    "CODa/sequence/wdisi_coda_sequence.pth|copy|/robodata/aaadkins/object-identification/results/CODa_models/WhereDidISeeIt_CODa_sequence2_bsz48_SGD_lr0.001/2024-12-07_05-07-39/ckpt_epoch_97.pth"

    # ---- CODa / region-based split ----
    "CODa/region/clover_coda_region.pth|convert|/robodata/aaadkins/object-identification/results/CODa_models/SelaConVitAdlAuxContPredF2_CODa_region_contr_only_bsz40_SGD_lr0.001/2024-12-16_18-43-05/ckpt_epoch_3.pth"
    "CODa/region/reobj_coda_region.pth|copy|/robodata/aaadkins/object-identification/results/CODa_models/ReObj_CODa_region_bsz48_SGD_lr0.01/2024-05-07_20-15-04/ckpt_epoch_11.pth"
    "CODa/region/wdisi_coda_region.pth|copy|/robodata/aaadkins/object-identification/results/CODa_models/WhereDidISeeIt_CODa_region_bsz48_SGD_lr0.001/2024-05-05_22-19-06/ckpt_epoch_19.pth"

    # CODa class-generalization eval uses the region-trained CLOVER ckpt
    # (no separate class-split checkpoint exists). CODa random was never
    # trained for the paper (no _random_ family in the cleanup audit's
    # pinned list). See README "Note on the class split" + "Note on the
    # random split".

    # ---- ScanNet ----
    # All from dlee's modern-layout clover clone, already in slim {"net": ...}
    # format. cp directly (no surgery needed). Resolved via brief #6
    # (06_scannet_checkpoint_report.md), all four rows match the paper's
    # Table VII within rounding.
    "ScanNet/clover_scannet.pth|copy|/robodata/dlee/Projects/clover/output/train/runs/ScanNet/CLOVER/2025-06-26_20-14-26/ckpt/epoch_31_0.6951.pth"
    "ScanNet/reobj_scannet.pth|copy|/robodata/dlee/Projects/clover/output/train/runs/ScanNet/ReOBJ/2025-06-26_20-14-49/ckpt/e10_0.5289.pth"
    "ScanNet/wdisi_scannet.pth|copy|/robodata/dlee/Projects/clover/output/train/runs/ScanNet/WDISI/2025-06-28_09-16-36/ckpt/e19_0.5786.pth"
    # FFA on ScanNet is parameter-free (frozen DINOv2 + mean-pool); nothing
    # to upload.
)

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    echo ">>> Dry-run mode: no files will be written."
fi

mkdir -p "$OUT_DIR"

passed=0
failed=0
failures=()

for entry in "${CHECKPOINTS[@]}"; do
    out_name="${entry%%|*}"
    rest="${entry#*|}"
    mode="${rest%%|*}"
    in_path="${rest#*|}"
    out_path="$OUT_DIR/$out_name"

    echo
    echo "================================================================"
    echo ">>> $out_name  ($mode)"
    echo "    input:  $in_path"
    echo "    output: $out_path"
    echo "================================================================"

    if [[ ! -f "$in_path" ]]; then
        echo "    SKIP — input file does not exist"
        failures+=("$out_name (input missing)")
        failed=$((failed + 1))
        continue
    fi

    case "$mode" in
        convert)
            DRY_RUN_FLAG=()
            (( DRY_RUN )) && DRY_RUN_FLAG=(--dry-run)
            if python "$SCRIPT_DIR/convert_dev_checkpoint.py" \
                    --input "$in_path" \
                    --output "$out_path" \
                    "${DRY_RUN_FLAG[@]}"; then
                passed=$((passed + 1))
            else
                failures+=("$out_name (conversion failed)")
                failed=$((failed + 1))
            fi
            ;;
        copy)
            if (( DRY_RUN )); then
                echo "    DRY-RUN: would cp $in_path -> $out_path"
                passed=$((passed + 1))
            else
                mkdir -p "$(dirname "$out_path")"
                if cp "$in_path" "$out_path"; then
                    bytes=$(stat -c%s "$out_path")
                    echo "    wrote $out_path ($(awk -v b="$bytes" 'BEGIN{printf "%.1f MB", b/1e6}'))"
                    passed=$((passed + 1))
                else
                    failures+=("$out_name (copy failed)")
                    failed=$((failed + 1))
                fi
            fi
            ;;
        *)
            echo "    ERROR: unknown mode '$mode' (expected 'convert' or 'copy')"
            failures+=("$out_name (bad mode)")
            failed=$((failed + 1))
            ;;
    esac
done

echo
echo "================================================================"
echo ">>> Summary: $passed staged, $failed failed"
if (( failed > 0 )); then
    for f in "${failures[@]}"; do
        echo "    - $f"
    done
    exit 1
fi

if (( ! DRY_RUN )); then
    echo
    echo ">>> Next step: smoke-test the CLOVER checkpoints in the container."
    echo "    (baselines don't need smoke-testing — their load was already"
    echo "    verified in the ReObj/WDISI report.)"
    echo "    ./run_docker.sh"
    echo "    # inside the container:"
    echo "    pip install -e ."
    echo "    ./scripts/batch_smoke_test.sh"
fi
