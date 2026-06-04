#!/usr/bin/env bash
# Extract CODa raw image per-sequence zips in place. Idempotent: sequences
# whose target directory already exists and is non-empty are skipped.
#
# Only sequences that actually have CODa Re-ID annotations are extracted.
# Sequences absent from the annotation release (8, 14, 15, 22) are intentionally
# excluded — even though their archives exist on disk, they would never be
# loaded by the dataset.
#
# Usage:
#   ./scripts/extract_coda_raw.sh                  # serial (default JOBS=1)
#   JOBS=2 ./scripts/extract_coda_raw.sh           # 2 unzips in parallel
#   ./scripts/extract_coda_raw.sh --dry-run        # show what would be done
#
# Env vars:
#   CODA_RAW_ROOT  - directory holding cam0/, cam1/ with <n>.zip files inside.
#                    Default: /robodata/aaadkins/Datasets/CODa/2d_raw
#   LOG_DIR        - where to write per-sequence stdout/stderr logs.
#                    Default: $CODA_RAW_ROOT/.extract_logs
#   JOBS           - number of concurrent unzip processes (default: 1).
#                    /robodata is networked; 2 may help by overlapping CPU
#                    decompression on one zip with I/O wait on another, but
#                    much more than that risks saturating the NFS link.
set -euo pipefail

CODA_RAW_ROOT="${CODA_RAW_ROOT:-/robodata/aaadkins/Datasets/CODa/2d_raw}"
LOG_DIR="${LOG_DIR:-$CODA_RAW_ROOT/.extract_logs}"
JOBS="${JOBS:-1}"

if [[ ! -d "$CODA_RAW_ROOT" ]]; then
    echo "error: CODA_RAW_ROOT does not exist: $CODA_RAW_ROOT" >&2
    exit 1
fi

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

# Sequences with annotation data on the CODa Re-ID release.
SEQUENCES=(0 1 2 3 4 5 6 7 9 10 11 12 13 16 17 18 19 20 21)
CAMERAS=(cam0 cam1)

mkdir -p "$LOG_DIR"

start_time=$(date +%s)

# Build the list of (cam seq) pairs that still need work.
pending=()
skipped=0
missing=0
for cam in "${CAMERAS[@]}"; do
    for seq in "${SEQUENCES[@]}"; do
        dst="$CODA_RAW_ROOT/$cam/$seq"
        zip="$CODA_RAW_ROOT/$cam/$seq.zip"
        if [[ -d "$dst" ]] && [[ -n "$(ls -A "$dst" 2>/dev/null)" ]]; then
            printf "skip:    %s/%-3s  (already extracted, %s entries)\n" \
                "$cam" "$seq" "$(ls "$dst" | wc -l)"
            skipped=$((skipped + 1))
            continue
        fi
        if [[ ! -f "$zip" ]]; then
            printf "missing: %s/%-3s  (%s not found)\n" "$cam" "$seq" "$zip"
            missing=$((missing + 1))
            continue
        fi
        pending+=("$cam $seq")
    done
done

echo
echo ">>> ${#pending[@]} sequence(s) pending, ${JOBS} job(s) in parallel"
echo

if (( ${#pending[@]} == 0 )); then
    echo "Nothing to extract."
    exit 0
fi

if (( DRY_RUN )); then
    for entry in "${pending[@]}"; do
        read -r cam seq <<<"$entry"
        size=$(du -h "$CODA_RAW_ROOT/$cam/$seq.zip" | awk '{print $1}')
        printf "DRYRUN:  %s/%-3s  (would extract %s zip)\n" "$cam" "$seq" "$size"
    done
    exit 0
fi

# Worker invoked for each (cam, seq) pair. Self-contained so it can run under
# parallel/xargs.
do_extract() {
    local cam="$1"
    local seq="$2"
    local zip="$CODA_RAW_ROOT/$cam/$seq.zip"
    local dst="$CODA_RAW_ROOT/$cam/$seq"
    local log="$LOG_DIR/$cam-$seq.log"
    local size
    size=$(du -h "$zip" | awk '{print $1}')
    local seq_start
    seq_start=$(date +%s)
    printf "[%s] start:   %s/%-3s  (%s)\n" "$(date +%H:%M:%S)" "$cam" "$seq" "$size"
    if unzip -q -n "$zip" -d "$CODA_RAW_ROOT/$cam/" >"$log" 2>&1; then
        local dur=$(($(date +%s) - seq_start))
        local entries
        entries=$(ls "$dst" 2>/dev/null | wc -l)
        printf "[%s] done:    %s/%-3s  in %4ds (%s entries)\n" \
            "$(date +%H:%M:%S)" "$cam" "$seq" "$dur" "$entries"
    else
        printf "[%s] FAILED:  %s/%-3s  see %s\n" \
            "$(date +%H:%M:%S)" "$cam" "$seq" "$log"
        return 1
    fi
}
export -f do_extract
export CODA_RAW_ROOT LOG_DIR

# Dispatch. xargs -P "$JOBS" runs up to JOBS workers concurrently.
failed_pairs=()
printf "%s\n" "${pending[@]}" \
    | xargs -P "$JOBS" -L 1 bash -c 'do_extract "$@"' _ \
    || failed_pairs+=("(some workers reported failure)")

dur=$(( $(date +%s) - start_time ))
echo
echo "================================================================"
echo "Considered: $((${#pending[@]} + skipped + missing))"
echo "  already extracted (skipped): $skipped"
echo "  newly extracted (attempted): ${#pending[@]}"
echo "  missing zip:                 $missing"
echo "  worker failures reported:    ${#failed_pairs[@]}"
echo "Elapsed: ${dur}s with JOBS=$JOBS"
if (( ${#failed_pairs[@]} > 0 )); then
    echo
    echo "Some workers reported failure. Check per-sequence logs in $LOG_DIR."
    exit 1
fi
