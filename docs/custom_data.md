# Running CLOVER on Your Own Data

This guide extends the README's [Running CLOVER on Your Own
Data](../README.md#running-clover-on-your-own-data) section. It walks through
four ways to apply released CLOVER checkpoints to data that did not come from
CODa Re-ID or ScanNet: pre-cropped images, full images + bounding boxes,
building and querying a MapCLOVER map from your own gallery, and chaining a
YOLOv11 detector upstream. What is **not** covered: training, fine-tuning, or
adapting CLOVER to a non-RGB modality — see [What is not yet
supported](#7-what-is-not-yet-supported).

For installation, dataset layout, and the released-checkpoint table, see the
[main README](../README.md). This guide assumes you have already worked
through those.

---

## 1. Overview

CLOVER produces a fixed-dimensional appearance descriptor for each object
observation. The released checkpoints expect an RGB image cropped around the
object (with a small margin), resized to 224×224, and ImageNet-normalized;
they output a 1024-d content vector (or a 128-d projection-head vector — see
each path's `--use-head` flag).

What this guide does **not** rebuild from scratch: the bbox JSON schema, the
CODa annotation schema, or the MapCLOVER configs — those live in the README
and are referenced here.

## 2. Prerequisites

- The repo is installed (Docker image built or `pip install -e .` complete).
  See [README — Installation](../README.md#installation).
- The DINOv2 ViT-L/14 backbone is at
  `pretrained_models/dinov2_vitl14_pretrain.pth`. See [README — Pretrained
  DINOv2 backbone](../README.md#pretrained-dinov2-backbone).
- A released CLOVER checkpoint is in `checkpoints/`. For custom data the
  region-trained `clover_coda_region.pth` is the most generally applicable
  starting point; the sequence checkpoint also works. See [README — Pretrained
  Models](../README.md#pretrained-models).
- Your own image data, plus — depending on the path — bounding boxes or an
  upstream detector.
- A CUDA GPU (the public model assumes `.cuda()`).

Commands below are written for the Docker container shipped with the repo. If
you installed locally with pip, drop the `./run_docker.sh ...` wrapper and run
the inner `python ...` directly.

---

## 3. Path 1 — Pre-cropped images → embeddings

The fastest path. If you already have one image per object observation, cropped
to the object (your own detector, hand-cropped, an existing pipeline, etc.),
[`scripts/extract_embeddings.py`](../scripts/extract_embeddings.py) is the
runnable example. Same command as in the README:

```bash
python scripts/extract_embeddings.py \
  --checkpoint checkpoints/clover_coda_region.pth \
  --input-dir  /path/to/cropped_images/ \
  --output     embeddings.npz \
  --device     cuda
```

Output is a single `.npz` with `filenames` (N,) and `embeddings` (N, 1024)
arrays. Pass `--use-head` for the 128-d projection-head output instead.

This path skips the `TransformCLOVER` margin-aware crop because you have
already done the cropping yourself; if you want the exact pipeline the
released checkpoints saw during eval — including the configured 10-pixel
margin and square-padding — use Path 2 below.

---

## 4. Path 2 — Full images + bounding boxes

### 4a. Extract embeddings from images + boxes

For each observation, supply the full image and an `xyxy` bounding box. The
script reproduces the full `TransformCLOVER` eval pipeline so the resulting
descriptors are bit-equivalent to what `src/eval.py` produces from the same
inputs. Ship the bbox file as a JSON list of `{"image", "bbox", "class"?}`
entries (the same schema used by `query_map.py` — see §4b):

```bash
python scripts/extract_embeddings_with_bboxes.py \
  --checkpoint checkpoints/clover_coda_region.pth \
  --images-dir /path/to/full_images/ \
  --bboxes     /path/to/bboxes.json \
  --output     embeddings.npz
```

Output `.npz` contains `images` (N,), `bboxes` (N, 4), `classes` (N,), and
`embeddings` (N, 1024). Pass `--use-head` for 128-d projection-head outputs.

The script is a thin wrapper around the `extract_from_images` helper used by
MapCLOVER's query path, so it stays in sync with how the rest of the pipeline
crops + normalizes inputs. See
[`scripts/extract_embeddings_with_bboxes.py`](../scripts/extract_embeddings_with_bboxes.py)
for the full implementation.

### 4b. Querying an existing map with your own bboxes

If you already built a MapCLOVER map (see Path 3), `src/query_map.py` accepts
the same `images_dir` + `bboxes` form and returns per-query top-N matches and
similarity scores:

```bash
python src/query_map.py \
  ckpt_path=checkpoints/clover_coda_region.pth \
  map_file=<path>/sampled_objs.json \
  query.images_dir=/path/to/full_images/ \
  query.bboxes=/path/to/bboxes.json \
  query.top_n=5
```

**Bbox JSON schema.** A list, one entry per query observation:

```json
[
  {"image": "frame_0001.png", "bbox": [x1, y1, x2, y2], "class": 1},
  {"image": "frame_0001.png", "bbox": [x1, y1, x2, y2]},
  {"image": "frame_0002.png", "bbox": [x1, y1, x2, y2], "class": 0}
]
```

- `image` — path relative to `images_dir` (or `--images-dir` in Path 4a).
- `bbox` — `[x1, y1, x2, y2]` in pixels (xyxy, same as YOLO's `xyxy`).
- `class` — optional integer class id. When present, `query_map.py` restricts
  matching to instances of that class; when omitted, the query is matched
  against all classes in the map. The matching CODa class ids are
  `{Tree: 0, Pole: 1, Bollard: 2}` for the default 3-class checkpoints (see
  [`src/datasets/coda.py`](../src/datasets/coda.py)).

Writes per-query top-N matches and similarity scores to `matches.json` in the
Hydra run's output directory.

---

## 5. Path 3 — Build a MapCLOVER map from your own gallery

`src/generate_map.py` consumes a `CODataset` and produces a serialized
representative-set map (`sampled_objs.json`) that `query_map.py` can match
against. The gallery dataset config lives at
[`configs/mapclover/dataset/coda_map_gallery.yaml`](../configs/mapclover/dataset/coda_map_gallery.yaml)
— it controls which CODa sequences make up the gallery, the per-mode skip
factor, and the data root.

### Option A (recommended) — write your data in the CODa annotation format

`CODataset` is the only loader the public pipeline knows how to instantiate.
The simplest way to point it at custom data is to write per-frame annotations
and per-class global 3D bboxes in the documented CODa layout
(see [README — Annotation schema](../README.md#coda-re-id) and the `data/CODa/`
tree shown there). Concretely:

```
my_data/CODa/
├── 2d_raw/cam0/<sequence>/2d_raw_cam0_<sequence>_<frame>.png
├── 3d_bbox/global/<Class>.json
└── annotations/cam0/<sequence>/<frame>.json
```

Then build the map with `paths.data_dir` overridden to the parent of `CODa/`,
and gallery sequence ids overridden to the sequences you populated:

```bash
python src/generate_map.py \
  ckpt_path=checkpoints/clover_coda_region.pth \
  paths.data_dir=/path/to/my_data \
  dataset.test_sequences=[42] \
  dataset.skip_test=1 \
  mapclover.sampler.num_rep_per_obj=5
# -> output/mapclover_generate/runs/.../sampled_objs.json
```

Query the resulting map either with another `CODataset` split (a second set of
sequence ids in `coda_map_query.yaml`) or with the image+bbox form documented
in §4b.

**Class set.** The 3-class default in
[`src/datasets/coda.py:28-37`](../src/datasets/coda.py#L28-L37) (Tree, Pole,
Bollard) gates which `3d_bbox/global/<Class>.json` files the loader looks for
and which `instances[].class` entries it keeps. If your data has different
classes, edit `classes_id` or extend it before running.

### Option B (escape hatch) — bring pre-computed embeddings

If reformatting your data is impractical, you can side-step the dataset
loader: produce embeddings yourself with Path 2a, then write a small script
that constructs `map.base_types.ObjectMap` from them (`{class_id: {instance_id:
[ObjObsData(tensor), ...]}}`) and runs the same sampler/scorer as
`generate_map.py`. This is a code-writing exercise — the public repo does not
ship a CLI wrapper for it. See `src/generate_map.py` and
`src/map/feature_extraction.py` for the reference flow.

---

## 6. Path 4 — YOLOv11 detection upstream

The detector → CLOVER pipeline pattern: run YOLOv11 to get xyxy boxes per
frame, write them as the bbox JSON schema in §4b, then run Path 2a or 4b.
`ultralytics` is **not** a CLOVER dependency — install separately:

```bash
pip install ultralytics
```

A minimal converter that turns YOLOv11 output into the bbox JSON schema:

```python
import json
from pathlib import Path
from ultralytics import YOLO

model = YOLO("yolo11n.pt")              # ~6 MB COCO-pretrained
images_dir = Path("/path/to/full_images/")
entries = []
for img_path in sorted(images_dir.glob("*.png")):
    # Optional: pass classes=[9, 10, 11, 13] to keep only COCO traffic light /
    # fire hydrant / stop sign / bench, which are the closest matches to CODa.
    results = model.predict(str(img_path), verbose=False)
    for r in results:
        for box, cls in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist()):
            entries.append({
                "image": img_path.name,
                "bbox": [int(v) for v in box],
                "class": int(cls),       # COCO class id, NOT CODa class id
            })
json.dump(entries, open("bboxes.json", "w"), indent=2)
```

Then chain into Path 2a or §4b:

```bash
python scripts/extract_embeddings_with_bboxes.py \
  --checkpoint checkpoints/clover_coda_region.pth \
  --images-dir /path/to/full_images/ \
  --bboxes     bboxes.json \
  --output     embeddings.npz
```

**Caveats**

- Pretrained YOLOv11 uses the 80-class COCO label set; CODa Re-ID's 8 classes
  (Tree, Pole, Bollard, Informational_Sign, Traffic_Sign, Trash_Can,
  Fire_Hydrant, Emergency_Phone) do not line up with COCO. Expect to either
  filter to the COCO classes that approximately match (`fire hydrant`, `stop
  sign`, `traffic light`, `bench`) or fine-tune a YOLO model on CODa-like
  labels.
- Because the `class` field in the bbox JSON is passed straight through to
  `query_map.py`'s class-restricted matching, you generally do not want to
  ship COCO ids into a query against a CODa-trained map — drop the `class`
  key from the entries, or remap to CODa ids before running.
- Retrieval quality drops relative to clean human-annotated boxes; the
  supplemental document
  ([`docs/supplemental.pdf`](supplemental.pdf)) reports YOLOv11 detection
  numbers on the sequence split for reference.

The presentation of this section is intentionally short — YOLOv11's CLI and
Python API are well-documented upstream, and the only piece specific to CLOVER
is the bbox JSON shape.

---

## 7. What is not yet supported

These workflows are **not** wired up in the public repo — they require custom
code:

- **Training CLOVER on a new dataset.** The training loop in
  [`src/train.py`](../src/train.py) hands `model.forward(batch, mode="train")`
  a dict matching the `CODataset` contract — `__getitem__` returns
  `{"images": [...], "label": int, "class": int, "sequence": int, "weather":
  int, "viewpoint": tensor(3,)}`. Supporting a new dataset means writing a new
  `Dataset` class that produces this dict and adding the corresponding Hydra
  configs under `configs/dataset/` and `configs/experiment/`. We do not ship
  a skeleton for this.
- **Fine-tuning the released checkpoints.** Same requirement as training from
  scratch: a `Dataset` matching the contract above.
- **Non-RGB or domain-shifted inputs** (depth, thermal, synthetic). The
  released backbone is RGB DINOv2 ViT-L/14; transferring to other modalities
  is an open research problem and is not addressed here.
- **Multi-GPU / distributed training or inference.** The training loop and
  feature-extraction helpers assume a single GPU (`model.net.cuda()`,
  `_load_image_rgb` + serial batching). DDP / multi-GPU wiring would need to
  be added.

If you hit a use case that is not covered, open an issue on the
[GitHub Issues page](https://github.com/ut-amrl/clover/issues).

---

## 8. Wrapping up

The patterns in this guide compose into a full re-identification stack:
detector → CLOVER descriptor → MapCLOVER lookup. For batch processing it is
usually worth saving the intermediate embeddings (Paths 1, 2a, 4) and the
matching bboxes to disk, so that re-running the matching step does not pay the
descriptor cost again. For online robot inference, keep the model on GPU
between frames, batch detections per-frame, and tune `--batch-size` to your
GPU's memory headroom (the 1024-d content vector is the cheaper output and is
what MapCLOVER's similarity scoring operates on).

For long-term reliability across days/weather/viewpoints — the case CLOVER was
designed for — pipe the descriptors through MapCLOVER rather than retaining
every raw observation. The representative-set design summarized in the README
([MapCLOVER §1](../README.md#mapclover)) keeps the map small while preserving
the appearance variance the contrastive training surfaced.
