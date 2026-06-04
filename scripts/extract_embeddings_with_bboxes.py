"""Extract CLOVER embeddings from full images + bounding boxes.

Companion to ``scripts/extract_embeddings.py`` for users who have full
(uncropped) images and per-instance bounding boxes — e.g. produced by a
detector like YOLOv11. Unlike ``extract_embeddings.py``, this script reproduces
the full eval-mode ``TransformCLOVER`` pipeline (margin-aware crop, square pad,
resize, ImageNet normalize), so output descriptors match the ones the released
checkpoints produce when run through ``src/eval.py``.

Usage:
  python scripts/extract_embeddings_with_bboxes.py \\
      --checkpoint checkpoints/clover_coda_region.pth \\
      --images-dir /path/to/full_images/ \\
      --bboxes     /path/to/bboxes.json \\
      --output     embeddings.npz

The bbox JSON is a list of entries::

  [
    {"image": "frame_0001.png", "bbox": [x1, y1, x2, y2], "class": 1},
    {"image": "frame_0001.png", "bbox": [x1, y1, x2, y2]},
    ...
  ]

``image`` is a path relative to ``--images-dir``. ``bbox`` is xyxy in pixels
(same convention as the CODa Re-ID per-frame annotations and YOLO ``xyxy``
output). ``class`` is optional and is passed through to the output for
downstream filtering.

Output (numpy ``.npz``):
  images      (N,)        # input image filenames (relative to --images-dir)
  bboxes      (N, 4)      # int32 xyxy
  classes     (N,)        # int32, -1 if no "class" key was given
  embeddings  (N, 1024)   # content vector (or 128-d projection head if --use-head)

Notes:
- Requires a CUDA GPU (the public CLOVER model assumes ``.cuda()``).
- The DINOv2 ViT-L/14 backbone must be at
  ``pretrained_models/dinov2_vitl14_pretrain.pth`` (see README Installation).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Imports below depend on src/ being on sys.path.
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from utils.misc import load_model  # noqa: E402


def build_model(checkpoint_path: Path):
    """Instantiate CLOVER and load a released checkpoint via the eval Hydra config."""
    config_dir = REPO_ROOT / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="eval",
            overrides=["experiment=coda_sequence/clover"],
        )
    model = instantiate(cfg.model)
    load_model(model, str(checkpoint_path))
    if not torch.cuda.is_available():
        raise RuntimeError("CLOVER requires a CUDA GPU for inference.")
    model.net = model.net.cuda().eval()
    transform = instantiate(cfg.model.img_transform)
    return model, transform


def load_bbox_entries(bboxes_file: Path, images_dir: Path):
    """Return aligned lists: ``(image_paths, image_names, bboxes, class_ids)``."""
    with open(bboxes_file, "r") as f:
        entries = json.load(f)
    image_paths, image_names, bboxes, class_ids = [], [], [], []
    for e in entries:
        image_paths.append(str(images_dir / e["image"]))
        image_names.append(e["image"])
        bboxes.append([int(v) for v in e["bbox"]])
        class_ids.append(int(e["class"]) if "class" in e else -1)
    return image_paths, image_names, bboxes, class_ids


def load_image_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def extract(model, transform, image_paths, bboxes, batch_size, use_head):
    feats = []
    batch_imgs: list[torch.Tensor] = []

    def flush():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).cuda(non_blocking=True)
        feats.append(model.net(x, use_head=use_head).cpu())
        batch_imgs.clear()

    for path, bbox in zip(image_paths, bboxes):
        img = load_image_rgb(path)
        batch_imgs.append(transform(img=img, bbox=bbox, mode="eval"))
        if len(batch_imgs) >= batch_size:
            flush()
    flush()

    if not feats:
        return np.empty((0, 0), dtype=np.float32)
    return torch.cat(feats, dim=0).numpy().astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="Released CLOVER .pth file.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Directory containing the full images.")
    parser.add_argument("--bboxes", required=True, type=Path, help="JSON file: [{'image', 'bbox', ['class']}, ...]")
    parser.add_argument("--output", required=True, type=Path, help="Where to write the .npz output.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--use-head",
        action="store_true",
        help="Return projection-head outputs (128-d). Default: 1024-d content vector.",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    if not args.images_dir.is_dir():
        print(f"error: images dir not found: {args.images_dir}", file=sys.stderr)
        return 1
    if not args.bboxes.is_file():
        print(f"error: bboxes JSON not found: {args.bboxes}", file=sys.stderr)
        return 1

    print(f"loading model from {args.checkpoint} ...")
    model, transform = build_model(args.checkpoint)

    image_paths, image_names, bboxes, class_ids = load_bbox_entries(args.bboxes, args.images_dir)
    if not image_paths:
        print(f"error: bbox JSON is empty: {args.bboxes}", file=sys.stderr)
        return 1

    print(f"extracting {len(image_paths)} embeddings ...")
    embeddings = extract(model, transform, image_paths, bboxes, args.batch_size, args.use_head)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        images=np.array(image_names, dtype=object),
        bboxes=np.array(bboxes, dtype=np.int32),
        classes=np.array(class_ids, dtype=np.int32),
        embeddings=embeddings,
    )
    print(f"wrote {args.output} — {len(image_names)} crops, dim={embeddings.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
