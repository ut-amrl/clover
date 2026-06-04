"""Convert a CLOVER checkpoint from the legacy `SelaConVitAdlAuxContPred(F2)`
architecture (development repo at object-identification/) into the slim form
expected by this repository's `CLOVER_Net`.

The legacy architecture defines several branches that the published CLOVER
model does not use:
  - `additional_encoders.*`   (ViT encoder feeding the style branch)
  - `joint_mlp.*`             (style head)
  - `downstream_processors.*` (ConditionPredictionNet + ViewDiffMagNet aux heads)
  - `generator.*`             (legacy reconstructive variant; usually absent)

For runs trained with only the supervised contrastive loss (e.g. the
`contr_only` family that backs the paper), those branches received zero
gradient and their weights are dead bytes. This script drops them. It also
renames the one shared submodule that differs in name:

  legacy `content_mlp.*`  ->  public `content_head.*`

The resulting checkpoint is in this repo's format:
  {"net": <state_dict>, "epoch": <int|None>, "cfg": <dict|None>,
   "source_checkpoint": <input path>}

Usage:
  python scripts/convert_dev_checkpoint.py \
      --input  /robodata/aaadkins/object-identification/results/.../ckpt_epoch_92.pth \
      --output checkpoints/clover_coda_sequence.pth

Run with --dry-run to print what would be dropped/renamed without saving.

Verify the converted checkpoint loads cleanly:
  python -c "
  import torch, hydra
  from hydra import initialize_config_dir, compose
  from hydra.utils import instantiate
  with initialize_config_dir(version_base='1.3',
          config_dir='$(pwd)/configs'):
      cfg = compose(config_name='train', overrides=['experiment=coda_sequence/clover'])
  net = instantiate(cfg.model.net)
  ckpt = torch.load('checkpoints/clover_coda_sequence.pth',
                    map_location='cpu')
  missing, unexpected = net.load_state_dict(ckpt['net'], strict=False)
  print('missing:', missing); print('unexpected:', unexpected)
  "

Both `missing` and `unexpected` should be empty when the source checkpoint
matches the public CLOVER config (in particular,
`content_mlp_layers`, `content_length`, and
`projection_head_for_learning_content_dim` must agree).
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import torch

# Top-level legacy attributes that have no equivalent in the public CLOVER_Net.
# `style_head.*` is the style-branch head whose weights are dead bytes after
# zero-weight style loss training; `additional_encoders.*` is the ViT that
# would have fed it; `downstream_processors.*` is the auxiliary condition /
# viewpoint prediction heads; `joint_mlp.*` and `generator.*` are vestigial
# attribute names from earlier dev-repo variants — usually absent but listed
# here defensively.
LEGACY_PREFIXES_TO_DROP: tuple[str, ...] = (
    "additional_encoders.",
    "joint_mlp.",
    "downstream_processors.",
    "generator.",
    "style_head.",
)

# Empirically, the SelaConVitAdlAuxContPred(F2) checkpoints we have already
# use `content_head.*` (matching the public model's attribute name), not
# `content_mlp.*`. Keep this map for any earlier-lineage checkpoint that
# might still carry the old name — it's a safe no-op when the keys are
# already in the public naming.
LEGACY_RENAMES: dict[str, str] = {
    "content_mlp.": "content_head.",
}

# Keys that should pass through unchanged.
KEEP_PREFIXES: tuple[str, ...] = (
    "content_encoder.",
    "content_head.",
    "projection_head_for_learning_content.",
)


def _convert_state_dict(
    legacy_sd: dict[str, torch.Tensor],
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, list[str]]]:
    """Return (public_sd, summary) where summary categorises each input key."""
    new_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    summary: dict[str, list[str]] = {
        "kept": [],
        "renamed": [],
        "dropped": [],
        "unknown": [],
    }

    for key, tensor in legacy_sd.items():
        if any(key.startswith(p) for p in LEGACY_PREFIXES_TO_DROP):
            summary["dropped"].append(key)
            continue

        renamed = False
        for old_prefix, new_prefix in LEGACY_RENAMES.items():
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix) :]
                new_sd[new_key] = tensor
                summary["renamed"].append(f"{key} -> {new_key}")
                renamed = True
                break
        if renamed:
            continue

        if any(key.startswith(p) for p in KEEP_PREFIXES):
            new_sd[key] = tensor
            summary["kept"].append(key)
            continue

        summary["unknown"].append(key)

    return new_sd, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--input", required=True, type=Path, help="Legacy .pth file")
    parser.add_argument(
        "--output", type=Path, help="Where to write the converted checkpoint"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report key disposition without writing output.",
    )
    parser.add_argument(
        "--strict-unknown",
        action="store_true",
        help="Fail if any keys do not match a known prefix.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"error: input file does not exist: {args.input}", file=sys.stderr)
        return 1
    if not args.dry_run and args.output is None:
        print("error: --output is required unless --dry-run is set", file=sys.stderr)
        return 1

    legacy = torch.load(args.input, map_location="cpu", weights_only=False)
    if isinstance(legacy, dict) and "model" in legacy:
        legacy_sd = legacy["model"]
        epoch = legacy.get("epoch")
        legacy_cfg = legacy.get("cfg")
    elif isinstance(legacy, dict) and "net" in legacy:
        print(
            "note: input already looks like a public-format checkpoint; rewriting it"
            " through the converter is a no-op for known keys.",
            file=sys.stderr,
        )
        legacy_sd = legacy["net"]
        epoch = legacy.get("epoch")
        legacy_cfg = legacy.get("cfg")
    else:
        legacy_sd = legacy
        epoch = None
        legacy_cfg = None

    new_sd, summary = _convert_state_dict(legacy_sd)

    print(f"input:  {args.input}")
    print(f"  legacy keys: {len(legacy_sd)}")
    print(f"  kept:        {len(summary['kept'])}")
    print(f"  renamed:     {len(summary['renamed'])}")
    print(f"  dropped:     {len(summary['dropped'])}")
    print(f"  unknown:     {len(summary['unknown'])}")
    if summary["renamed"]:
        print("  examples of renames (first 5):")
        for line in summary["renamed"][:5]:
            print(f"    {line}")
    if summary["dropped"]:
        prefixes = sorted({k.split(".", 1)[0] for k in summary["dropped"]})
        print(f"  dropped top-level submodules: {prefixes}")
    if summary["unknown"]:
        print("  WARNING: unrecognised keys (kept out of the converted file):")
        for key in summary["unknown"][:10]:
            print(f"    {key}")
        if len(summary["unknown"]) > 10:
            print(f"    ... and {len(summary['unknown']) - 10} more")
        if args.strict_unknown:
            print("strict-unknown set; aborting without writing", file=sys.stderr)
            return 2

    if args.dry_run:
        print("dry-run: not writing output")
        return 0

    out = {
        "net": new_sd,
        "epoch": epoch,
        "cfg": legacy_cfg,
        "source_checkpoint": str(args.input),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(f"wrote {args.output} ({len(new_sd)} keys)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
