#!/usr/bin/env bash
# Download CODa raw images for the CODa Re-ID dataset, one sequence at a time,
# from the public UT-Austin Texas Robotics TACC mirror. Pulls full per-sequence
# archives and extracts only the requested cameras' raw image trees, dropping
# the rest of each archive once extracted.
#
# Source: https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/
# (no authentication required; archives are 40-110 GB each).
#
# This is a separate flow from `scripts/download_coda_reid_annotations.sh`
# (which fetches the small ~90 MB CODa Re-ID annotation pack). Both end up
# under the same on-disk layout below.
#
# Usage:
#   ./scripts/download_coda_raw.sh --all
#       Download every paper-relevant sequence (the 19 sequences with
#       annotations in the CODa Re-ID release: 0-7, 9-13, 16-21).
#   ./scripts/download_coda_raw.sh --sequences 0,1,2
#       Download a subset.
#   ./scripts/download_coda_raw.sh --sequences 3 --cameras cam0,cam1
#       Add cam1 (the released CLOVER loader uses cam0 by default; cam1 is
#       useful for future research expanding to both cameras).
#   ./scripts/download_coda_raw.sh --sequences 0 --output /custom/path/CODa
#       Write into a non-default location.
#
# Required: at least one of --all or --sequences <list>.
#
# Env vars / defaults:
#   --output           Where the extracted CODa/ root should live. If unset,
#                      defaults to ${CLOVER_DATA_ROOT}/CODa if CLOVER_DATA_ROOT
#                      is set, else <repo>/data/CODa.
#   --cameras          Comma-separated list. Default: cam0.
#   --keep-archive     Keep the downloaded .zip after extraction (default:
#                      delete to save disk).
#   --resume           Use curl -C - to resume partial downloads (default: on).
#
# After this script runs, the on-disk layout (per the README's Dataset Setup
# section) is:
#   <output>/2d_raw/cam0/<sequence>/<frame>.png
#
# Storage cost (rough):
#   - Each sequence zip is 40-110 GB on the wire.
#   - The 2d_raw/cam0/ subtree extracted from each is 15-45 GB on disk.
#   - All 19 sequences extracted: ~500 GB on disk for cam0 only.
#
# This script intentionally requires an explicit --all or --sequences so a
# user doesn't kick off a multi-hundred-GB download by accident.
set -euo pipefail

# -------- parse args --------
SEQUENCES=""
ALL=0
CAMERAS="cam0"
OUTPUT=""
KEEP_ARCHIVE=0
RESUME=1

usage() {
    sed -n '2,/^set -/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1
    exit "${1:-1}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all) ALL=1; shift ;;
        --sequences) SEQUENCES="$2"; shift 2 ;;
        --cameras) CAMERAS="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --keep-archive) KEEP_ARCHIVE=1; shift ;;
        --no-resume) RESUME=0; shift ;;
        -h|--help) usage 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage 1 ;;
    esac
done

if (( ALL == 0 )) && [[ -z "$SEQUENCES" ]]; then
    echo "error: pass --all or --sequences <comma-separated list>." >&2
    echo "       (this is a multi-hundred-GB download; --sequences keeps it bounded.)" >&2
    usage 1
fi

# Paper-relevant sequences (those with CODa Re-ID annotations on the release).
PAPER_SEQUENCES=(0 1 2 3 4 5 6 7 9 10 11 12 13 16 17 18 19 20 21)

if (( ALL )); then
    SEQ_LIST=("${PAPER_SEQUENCES[@]}")
else
    IFS=',' read -r -a SEQ_LIST <<< "$SEQUENCES"
fi
IFS=',' read -r -a CAM_LIST <<< "$CAMERAS"

# -------- resolve output --------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -z "$OUTPUT" ]]; then
    DATA_ROOT="${CLOVER_DATA_ROOT:-$REPO_ROOT/data}"
    OUTPUT="$DATA_ROOT/CODa"
fi
mkdir -p "$OUTPUT"

echo ">>> CODa raw image downloader"
echo "    output:    $OUTPUT"
echo "    cameras:   ${CAM_LIST[*]}"
echo "    sequences: ${SEQ_LIST[*]}"
echo ">>> source: https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/"
echo

BASE_URL="https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences"

failed=()
skipped=()

for seq in "${SEQ_LIST[@]}"; do
    seq_done=1
    for cam in "${CAM_LIST[@]}"; do
        dst="$OUTPUT/2d_raw/$cam/$seq"
        if [[ -f "$dst/.done" ]]; then
            echo "skip: $cam/$seq already extracted (.done marker)"
        else
            seq_done=0
        fi
    done

    if (( seq_done == 1 )); then
        skipped+=("$seq")
        continue
    fi

    zip_url="$BASE_URL/$seq.zip"
    tmp_zip="$OUTPUT/.staging-$seq.zip"

    # Probe size first so the user knows what's coming.
    UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36'
    size=$(curl -sI -A "$UA" "$zip_url" | awk -v IGNORECASE=1 '/^content-length:/ {print $2}' | tr -d '\r')
    if [[ -z "$size" ]]; then
        echo "warn: could not read content-length for $zip_url" >&2
    else
        human=$(awk -v b="$size" 'BEGIN{ split("B KB MB GB TB", u); s=1; while (b>1024 && s<5) { b/=1024; s++ } printf "%.1f %s", b, u[s] }')
        echo
        echo ">>> seq $seq archive: $human"
    fi

    # Download (resumable by default).
    echo ">>> downloading $zip_url"
    if (( RESUME )); then
        curl -fLA "$UA" -C - -o "$tmp_zip" "$zip_url" || {
            echo "error: download failed for seq $seq" >&2
            failed+=("$seq (download)")
            rm -f "$tmp_zip"
            continue
        }
    else
        curl -fLA "$UA" -o "$tmp_zip" "$zip_url" || {
            echo "error: download failed for seq $seq" >&2
            failed+=("$seq (download)")
            rm -f "$tmp_zip"
            continue
        }
    fi

    # Extract only the requested cameras' 2d_raw subtree.
    for cam in "${CAM_LIST[@]}"; do
        dst="$OUTPUT/2d_raw/$cam/$seq"
        if [[ -f "$dst/.done" ]]; then
            continue
        fi
        echo ">>> extracting 2d_raw/$cam/$seq/ from seq-$seq archive ..."
        # unzip preserves the archive's path, so files land under
        # $OUTPUT/2d_raw/<cam>/<seq>/...
        if unzip -q -n "$tmp_zip" "2d_raw/$cam/$seq/*" -d "$OUTPUT/" 2>/dev/null; then
            entries=$(ls "$dst" 2>/dev/null | wc -l)
            if (( entries == 0 )); then
                echo "warn: extracted 0 entries for $cam/$seq — archive layout may differ" >&2
                failed+=("$seq/$cam (no entries)")
                continue
            fi
            # Verify the filename contract the CODataset loader expects:
            # files must be named 2d_raw_<cam>_<seq>_<frame>.png. If the
            # TACC archive ever changes its layout (e.g. just <frame>.png),
            # the loader would silently fail every image lookup, so we
            # surface it here while the user can still act on it.
            sample=$(ls "$dst"/*.png 2>/dev/null | head -1 | xargs -r basename)
            if [[ -n "$sample" && "$sample" != 2d_raw_${cam}_${seq}_* ]]; then
                echo "warn: extracted PNGs for $cam/$seq are named '$sample'; the loader expects 2d_raw_${cam}_${seq}_<frame>.png" >&2
                echo "      do NOT rename or strip the prefix — the dataset loader (src/datasets/coda.py)" >&2
                echo "      builds image paths from info['image_file'] in each annotation, which is in that exact form." >&2
                failed+=("$seq/$cam (filename mismatch)")
                continue
            fi
            touch "$dst/.done"
            echo "    extracted $entries file(s) -> $dst"
        else
            echo "error: extraction failed for $cam/$seq" >&2
            failed+=("$seq/$cam (extract)")
        fi
    done

    if (( KEEP_ARCHIVE == 0 )); then
        rm -f "$tmp_zip"
    fi
done

echo
echo "================================================================"
echo ">>> summary"
echo "    requested sequences: ${#SEQ_LIST[@]}"
echo "    skipped (already extracted): ${#skipped[@]}"
echo "    failed: ${#failed[@]}"
if (( ${#failed[@]} > 0 )); then
    for f in "${failed[@]}"; do
        echo "      - $f"
    done
    exit 1
fi
echo ">>> done."
