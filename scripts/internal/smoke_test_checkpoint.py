"""Sanity-check a converted CLOVER checkpoint before uploading it to Drive.

Loads the public `CLOVER_Net`, pulls in a checkpoint produced by
`convert_dev_checkpoint.py`, runs a random batch through both the train-mode
(projection head) and eval-mode (content head) forward passes, and reports:

  - state-dict load report (missing / unexpected keys; both should be empty)
  - parameter count, checkpoint file size
  - output shapes in both modes, and whether the outputs are finite
  - the device the test ran on (CPU by default, --device cuda to override)

Usage:

  python scripts/smoke_test_checkpoint.py \
      --checkpoint checkpoints/clover_coda_sequence.pth

The DINOv2 backbone weights are required (the encoder loads them at
construction time). Place `dinov2_vitl14_pretrain.pth` under
`pretrained_models/` as documented in the README before running.

This script is CLOVER-specific. The baseline nets (ReObj, FFA, WDISI) take
different forward signatures (fg/bg crops, image+mask) and don't need
checkpoint conversion in the first place, so they have no smoke test here.

Exit codes:
  0 - all checks passed
  1 - invalid arguments / missing files
  2 - state-dict load reported missing or unexpected keys
  3 - forward pass crashed or produced non-finite values
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to the converted (public-format) checkpoint .pth file.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for the forward pass (default: cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for the dummy forward pass (default: 2).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Square image side length for the dummy input (default: 224).",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but no CUDA device is available", file=sys.stderr)
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    config_dir = repo_root / "configs"
    if not config_dir.is_dir():
        print(f"error: configs dir not found at {config_dir}", file=sys.stderr)
        return 1

    # Make the public src/ importable (so `models.clover.CLOVER` etc. resolves
    # without requiring `pip install -e .`).
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    print(f"== smoke test ==")
    print(f"  repo root:   {repo_root}")
    print(f"  checkpoint:  {args.checkpoint}")
    print(f"  size:        {args.checkpoint.stat().st_size / 1e6:.1f} MB")
    print(f"  model cfg:   configs/model/clover.yaml")
    print(f"  device:      {args.device}")

    # Build the model from the same Hydra config used at training time.
    # We pick coda_sequence/clover as the experiment to compose against — any
    # CODa or ScanNet experiment that uses model=clover would work; the model
    # surface tested is identical across them. We use experiment= rather than
    # just model=clover because the bare `eval` config's `dataset: coda`
    # default does not resolve to any real config file.
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="eval",
            overrides=["experiment=coda_sequence/clover"],
        )

    if "net" not in cfg.model:
        print("error: clover config has no `net` field; nothing to test", file=sys.stderr)
        return 1

    print("\n[1/4] instantiating model.net from config ...")
    try:
        net = instantiate(cfg.model.net)
    except Exception as exc:
        print(f"error: failed to instantiate model.net: {exc}", file=sys.stderr)
        return 1

    n_params = sum(p.numel() for p in net.parameters())
    print(f"      ok ({type(net).__name__}, {n_params / 1e6:.1f}M parameters)")

    print("\n[2/4] loading checkpoint state_dict ...")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # Accept either "net" (this repo's envelope) or "model" (dev repo's
    # envelope) — both label the same state_dict; see src/utils/misc.py.
    state_dict = ckpt.get("net", ckpt.get("model")) if isinstance(ckpt, dict) else None
    if state_dict is None:
        print(
            "error: checkpoint does not have a 'net' or 'model' state-dict key."
            " For a CLOVER checkpoint, run scripts/convert_dev_checkpoint.py first.",
            file=sys.stderr,
        )
        return 1

    result = net.load_state_dict(state_dict, strict=False)
    missing, unexpected = result.missing_keys, result.unexpected_keys
    print(f"      missing keys:    {len(missing)}")
    print(f"      unexpected keys: {len(unexpected)}")
    if missing:
        print("      first missing:    " + ", ".join(missing[:5]))
    if unexpected:
        print("      first unexpected: " + ", ".join(unexpected[:5]))

    print("\n[3/4] running dummy forward pass ...")
    net = net.to(args.device).eval()
    dummy = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=args.device)

    train_shape = eval_shape = None
    try:
        with torch.no_grad():
            train_out = net(dummy, use_head=True)
            train_shape = tuple(train_out.shape)
            train_finite = bool(torch.isfinite(train_out).all().item())

            eval_out = net(dummy, use_head=False)
            eval_shape = tuple(eval_out.shape)
            eval_finite = bool(torch.isfinite(eval_out).all().item())
    except Exception as exc:
        print(f"      forward pass crashed: {exc}", file=sys.stderr)
        return 3

    print(f"      train-mode output shape (use_head=True):  {train_shape}  finite={train_finite}")
    print(f"      eval-mode  output shape (use_head=False): {eval_shape}   finite={eval_finite}")

    print("\n[4/4] summary")
    issues = []
    if missing:
        issues.append(f"{len(missing)} missing key(s) — checkpoint does not fill the public model")
    if unexpected:
        issues.append(
            f"{len(unexpected)} unexpected key(s) — checkpoint carries weights the public model "
            "doesn't use (re-run convert_dev_checkpoint.py and check the dropped-prefix list)"
        )
    if train_shape is None or not train_finite:
        issues.append("train-mode forward did not produce finite outputs")
    if eval_shape is None or not eval_finite:
        issues.append("eval-mode forward did not produce finite outputs")

    if issues:
        print("      FAIL")
        for line in issues:
            print(f"        - {line}")
        return 2 if (missing or unexpected) else 3

    print("      OK — checkpoint is loadable and produces finite outputs")
    if "epoch" in ckpt:
        print(f"      source epoch: {ckpt['epoch']}")
    if ckpt.get("source_checkpoint"):
        print(f"      converted from: {ckpt['source_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
