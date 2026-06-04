#!/usr/bin/env bash
# Download the CODa Re-ID annotation pack from the Texas Data Repository
# directly into ./data/CODa/. Run from the repo root.
#
# Dataset: CODa Re-identification (Re-ID) Dataset
#   doi: 10.18738/T8/E9WFTW
#   size: ~90 MB total (14 files; we fetch the ones the loader needs)
#
# This grabs:
#   - 8 global 3D bbox JSONs (one per object class)  -> data/CODa/3d_bbox/global/
#   - annotations.tar.gz extracted in place           -> data/CODa/annotations/
#   - LICENSE for archival reference                   -> data/CODa/LICENSE
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# CLOVER_DATA_ROOT (or legacy DATA_DIR) is the host directory that will be
# bind-mounted as /clover/data inside the container. CODa lives in a CODa/
# subdirectory of that root. Default: <repo>/data/, which run_docker.sh also
# uses as its default.
DATA_ROOT="${CLOVER_DATA_ROOT:-${DATA_DIR:-$REPO_ROOT/data}}"
CODA_DIR="$DATA_ROOT/CODa"
BASE="https://dataverse.tdl.org/api/access/datafile"

# CloudFront in front of dataverse.tdl.org rejects curl's default User-Agent;
# any browser UA gets through.
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"

# Mapping: "<file-id>|<relative-output-path>"
# IDs from the Dataverse files API for doi:10.18738/T8/E9WFTW
FILES=(
    "776647|3d_bbox/global/Tree.json"
    "776645|3d_bbox/global/Pole.json"
    "776640|3d_bbox/global/Bollard.json"
    "776646|3d_bbox/global/Informational_Sign.json"
    "776644|3d_bbox/global/Traffic_Sign.json"
    "776643|3d_bbox/global/Trash_Can.json"
    "776642|3d_bbox/global/Fire_Hydrant.json"
    "776641|3d_bbox/global/Emergency_Phone.json"
    "778873|LICENSE"
    "776664|annotations.tar.gz"
)

mkdir -p "$CODA_DIR/3d_bbox/global" "$CODA_DIR/annotations"

for entry in "${FILES[@]}"; do
    id="${entry%%|*}"
    rel="${entry#*|}"
    out="$CODA_DIR/$rel"
    if [[ -s "$out" ]]; then
        echo "  skip (exists): $rel"
        continue
    fi
    mkdir -p "$(dirname "$out")"
    echo ">>> fetching $rel (id=$id)"
    curl -sSL -A "$UA" -o "$out" "$BASE/$id"
done

echo
echo ">>> extracting annotations.tar.gz"
tar -xzf "$CODA_DIR/annotations.tar.gz" -C "$CODA_DIR"
rm "$CODA_DIR/annotations.tar.gz"

echo
echo ">>> final layout:"
find "$CODA_DIR" -maxdepth 3 -type d | sort
echo
echo ">>> classes present:"
ls "$CODA_DIR/3d_bbox/global/"
echo
echo "Done. The CODa Re-ID annotation pack is in place."
echo
echo "Next step: download the raw images (much larger; ~500 GB for cam0)."
echo "  ./scripts/download_coda_raw.sh --sequences 0,1,2"
echo "  ./scripts/download_coda_raw.sh --all"
echo "(see ./scripts/download_coda_raw.sh --help for full options)"
