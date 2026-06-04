#!/usr/bin/env bash
# Build the CLOVER Docker image.
# Usage: ./build_docker.sh [optional-image-tag]   (default tag: clover:latest)
set -euo pipefail

IMAGE_TAG="${1:-clover:latest}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker build -t "$IMAGE_TAG" "$SCRIPT_DIR"
