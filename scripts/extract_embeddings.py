"""Extract CLOVER embeddings from a folder of pre-cropped object images.

For users who already have cropped object images (e.g. produced by a detector
like YOLOv11) and want to run CLOVER over them without setting up the full
training pipeline.

Usage:
  python scripts/extract_embeddings.py \\
      --checkpoint checkpoints/clover_coda_sequence.pth \\
      --input-dir /path/to/cropped_images/ \\
      --output embeddings.npz

The input directory should contain image files (.png, .jpg, .jpeg) — each
file is treated as one pre-cropped object observation. The script writes a
single `.npz` file mapping filenames to embeddings.

Output (numpy `.npz`):
  filenames  (N,)        # array of input filenames (relative to --input-dir)
  embeddings (N, D)      # D=1024 by default (content vector)
                         # D=128 if --use-head is set (projection head output)

Notes:
- Preprocessing assumes the input image is already cropped to the object
  region. It applies the same Resize + ImageNet-mean normalization that the
  released checkpoints saw during eval, but does NOT replicate the
  bbox-margin-aware cropping from `TransformCLOVER` (since you've already
  done the cropping). If you have full images + bounding boxes and want
  exact-training preprocessing, see the CODataset usage example in the
  README for the full pipeline.
- The CLOVER backbone is DINOv2 ViT-L/14, so place the foundation weights at
  the path documented in the README (`pretrained_models/dinov2_vitl14_pretrain.pth`)
  before running.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

NORMALIZE_MEAN = (0.485, 0.456, 0.406)  # ImageNet mean (DINOv2 default)
NORMALIZE_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224  # matches configs/model/clover.yaml's TransformCLOVER img_size

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def build_eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Resize + normalize, matching `TransformCLOVER`'s eval-mode pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def load_model(checkpoint_path: Path, device: torch.device):
    """Instantiate CLOVER_Net via Hydra and load the released checkpoint."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    config_dir = repo_root / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="eval",
            overrides=["experiment=coda_sequence/clover"],
        )

    net = instantiate(cfg.model.net)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("net", ckpt.get("model"))
    if state_dict is None:
        raise KeyError(
            f"Checkpoint at {checkpoint_path} has no 'net' or 'model' key."
        )
    net.load_state_dict(state_dict)
    net = net.to(device).eval()
    return net


def iter_image_files(input_dir: Path):
    """Yield image file paths under `input_dir` (recursive, sorted)."""
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            yield p


@torch.no_grad()
def extract(net, input_dir: Path, batch_size: int, use_head: bool, device: torch.device):
    """Run forward pass over all images in `input_dir`. Returns (filenames, embeddings)."""
    transform = build_eval_transform()
    filenames: list[str] = []
    embeddings: list[np.ndarray] = []
    batch_imgs: list[torch.Tensor] = []
    batch_names: list[str] = []

    def flush():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).to(device)
        emb = net(x, use_head=use_head).detach().cpu().numpy()
        embeddings.append(emb)
        filenames.extend(batch_names)
        batch_imgs.clear()
        batch_names.clear()

    for path in iter_image_files(input_dir):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {path}: {exc}", file=sys.stderr)
            continue
        batch_imgs.append(transform(img))
        batch_names.append(str(path.relative_to(input_dir)))
        if len(batch_imgs) >= batch_size:
            flush()
    flush()

    if not embeddings:
        return np.array([], dtype=object), np.empty((0, 0), dtype=np.float32)
    return np.array(filenames, dtype=object), np.concatenate(embeddings, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="Released CLOVER .pth file.")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory of pre-cropped object images.")
    parser.add_argument("--output", required=True, type=Path, help="Where to write the .npz output.")
    parser.add_argument("--batch-size", type=int, default=32, help="Forward batch size (default: 32).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Default: cpu.")
    parser.add_argument(
        "--use-head",
        action="store_true",
        help="Return projection-head outputs (128-d). Default returns content vector (1024-d).",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    if not args.input_dir.is_dir():
        print(f"error: input dir not found: {args.input_dir}", file=sys.stderr)
        return 1
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda but no CUDA device available", file=sys.stderr)
        return 1

    device = torch.device(args.device)
    print(f"loading model from {args.checkpoint} ...")
    net = load_model(args.checkpoint, device)
    print(f"scanning {args.input_dir} ...")
    filenames, embeddings = extract(net, args.input_dir, args.batch_size, args.use_head, device)
    if filenames.size == 0:
        print(f"error: no images found under {args.input_dir}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, filenames=filenames, embeddings=embeddings)
    print(f"wrote {args.output} — {len(filenames)} images, dim={embeddings.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
