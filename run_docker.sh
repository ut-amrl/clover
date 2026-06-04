#!/usr/bin/env bash
# Launch the CLOVER container with the repo, datasets, and pretrained models
# bind-mounted in. The repo itself always mounts at /clover. Datasets and
# pretrained weights mount underneath and CAN live anywhere on the host — they
# do not need to be inside the repo directory.
#
# Override host paths via env vars (any of these can point anywhere):
#   CLOVER_DATA_ROOT   -> mounted at /clover/data
#                        Subdirs like CODa/ and ScanNet/ go inside here.
#                        Default: <repo>/data
#   PRETRAINED_DIR     -> mounted at /clover/pretrained_models
#                        Holds DINOv2 backbone + downloaded CLOVER checkpoints.
#                        Default: <repo>/pretrained_models
#   CHECKPOINTS_DIR    -> mounted at /clover/checkpoints
#                        Holds released CLOVER paper checkpoints downloaded
#                        from Google Drive.
#                        Default: <repo>/checkpoints
#
# Optional overlay mounts (set only if your data is split across volumes):
#   CODA_RAW_IMAGES_DIR -> mounted read-only at /clover/data/CODa/2d_raw
#                          Use this when raw images already live on a shared
#                          volume that you don't want to copy or symlink into
#                          CLOVER_DATA_ROOT. The mount overlays the parent
#                          CLOVER_DATA_ROOT mount, so the container sees a
#                          single unified data/CODa/ tree.
#
# Examples:
#   ./run_docker.sh
#   CLOVER_DATA_ROOT=/path/to/clover-data ./run_docker.sh
#   CLOVER_DATA_ROOT=/path/to/clover-data \
#       CODA_RAW_IMAGES_DIR=/path/to/shared/CODa/2d_raw \
#       ./run_docker.sh
#
# Inside the container, you can run any of the documented `python src/train.py
# ...` commands directly — the editable install is baked into the image at
# build time, so no per-launch `pip install -e .` is needed.
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-clover:latest}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Accept CLOVER_DATA_ROOT (preferred) or legacy DATA_DIR.
DATA_ROOT="${CLOVER_DATA_ROOT:-${DATA_DIR:-$SCRIPT_DIR/data}}"
PRETRAINED_DIR="${PRETRAINED_DIR:-$SCRIPT_DIR/pretrained_models}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-$SCRIPT_DIR/checkpoints}"

mkdir -p "$DATA_ROOT" "$PRETRAINED_DIR" "$CHECKPOINTS_DIR"

EXTRA_MOUNTS=()
if [[ -n "${CODA_RAW_IMAGES_DIR:-}" ]]; then
    if [[ ! -d "$CODA_RAW_IMAGES_DIR" ]]; then
        echo "error: CODA_RAW_IMAGES_DIR is set to '$CODA_RAW_IMAGES_DIR' but that directory does not exist" >&2
        exit 1
    fi
    EXTRA_MOUNTS+=(-v "$CODA_RAW_IMAGES_DIR:/clover/data/CODa/2d_raw:ro")
fi

echo ">>> mounting:"
echo "    repo:        $SCRIPT_DIR        -> /clover"
echo "    data:        $DATA_ROOT         -> /clover/data"
echo "    pretrained:  $PRETRAINED_DIR    -> /clover/pretrained_models"
echo "    checkpoints: $CHECKPOINTS_DIR    -> /clover/checkpoints"
if [[ -n "${CODA_RAW_IMAGES_DIR:-}" ]]; then
    echo "    coda 2d_raw: $CODA_RAW_IMAGES_DIR -> /clover/data/CODa/2d_raw  (read-only)"
fi

docker run -it --rm \
    --gpus all \
    --shm-size=16g \
    -v "$SCRIPT_DIR":/clover \
    -v "$DATA_ROOT":/clover/data \
    -v "$PRETRAINED_DIR":/clover/pretrained_models \
    -v "$CHECKPOINTS_DIR":/clover/checkpoints \
    "${EXTRA_MOUNTS[@]}" \
    -w /clover \
    "$IMAGE_TAG"
