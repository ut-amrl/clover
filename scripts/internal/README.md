# Internal maintainer scripts

The scripts in this directory are **not part of the supported user-facing
workflow**. They were used to prepare the public CLOVER release from the
private development repo and are kept here for reproducibility / future
re-releases. They make assumptions about layouts (paths, dev-repo location,
internal storage volumes) that are specific to the maintainers' setup and
will not work out of the box on a fresh clone.

If you are an end user looking for the CODa download, embedding extraction,
or any other documented workflow, see the parent `scripts/` directory and
the main project [README](../../README.md) instead.

## Contents

| Script | Purpose |
|---|---|
| `convert_dev_checkpoint.py` | Convert a dev-repo CLOVER/ReObj/WDISI training checkpoint into the public-repo state-dict layout (drops legacy keys, keeps content head). |
| `batch_convert.sh` | Batch-driver around `convert_dev_checkpoint.py` for all paper checkpoints. |
| `smoke_test_checkpoint.py` | Load a converted checkpoint with the public repo's model code and report a single eval iteration to confirm the conversion didn't corrupt anything. |
| `batch_smoke_test.sh` | Batch-driver around `smoke_test_checkpoint.py` for all converted checkpoints. |
| `extract_coda_raw.sh` | Pulled raw CODa images from internal `/robodata`-style mounts before the public TACC mirror was wired up. Superseded for end users by `../download_coda_raw.sh`. |

## Why keep them

When the next batch of pretrained models needs to be released, or when the
dev repo gains another model variant we want to publish, these scripts are
the recipe. Re-running them from a fresh clone won't work without editing
hardcoded paths first; they are documentation-by-code, not a supported CLI.
