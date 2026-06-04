"""Inference: match new observations against an existing MapCLOVER map.

Loads a serialized object map and, for each query observation, returns the top-N
matching instances and their similarity scores. No ground truth / metrics — this
is the "use MapCLOVER on your own data" tool.

Two query input modes:

- **Dataset mode** (default): query a CODa split (``dataset=...``).
- **Image+bbox mode**: bring your own images + bounding boxes (e.g. from a
  detector). Provide ``query.images_dir`` and ``query.bboxes`` (a JSON list of
  ``{"image": <relative path>, "bbox": [x1, y1, x2, y2], "class": <optional int>}``).
  When a class is given, the query is matched against that class's instances;
  otherwise against all instances.

Examples
--------
::

    python src/query_map.py \\
        ckpt_path=checkpoints/clover_coda_region.pth \\
        map_file=output/.../sampled_objs.json query.top_n=5

    python src/query_map.py ckpt_path=... map_file=... \\
        query.images_dir=/path/to/images query.bboxes=/path/to/bboxes.json
"""

import json
import os
from dataclasses import dataclass

import hydra
from omegaconf import DictConfig

from map.base_types import ObjObsData
from map.feature_extraction import extract_from_dataset, extract_from_images, load_feature_model
from map.matching import match_observations
from map.serialization import customJsonReadFromFile
from utils.misc import seed_everything


@dataclass
class _Query:
    obj_obs_data: ObjObsData
    class_id: int | None


def _load_bbox_items(images_dir, bboxes_file):
    """Return ``(items, class_ids)`` from a bbox JSON describing image crops."""
    with open(hydra.utils.to_absolute_path(bboxes_file), "r") as f:
        entries = json.load(f)
    base = hydra.utils.to_absolute_path(images_dir)
    items = []
    class_ids = []
    for entry in entries:
        items.append((os.path.join(base, entry["image"]), entry["bbox"]))
        class_ids.append(entry.get("class"))
    return items, class_ids


@hydra.main(version_base="1.3", config_path="../configs", config_name="mapclover/query_map")
def main(cfg: DictConfig):
    for key, path in cfg.paths.items():
        cfg.paths[key] = hydra.utils.to_absolute_path(path)

    if cfg.get("seed") is not None:
        seed_everything(cfg.seed)

    if not cfg.get("map_file"):
        raise ValueError("query_map requires map_file=<path to sampled_objs.json>")

    model = load_feature_model(cfg)
    object_map = customJsonReadFromFile(hydra.utils.to_absolute_path(cfg.map_file))

    images_dir = cfg.query.get("images_dir")
    if images_dir:
        # Image + bounding box mode (bring-your-own-detector).
        transform = hydra.utils.instantiate(cfg.model.img_transform)
        items, class_ids = _load_bbox_items(images_dir, cfg.query.bboxes)
        feats = extract_from_images(model, items, transform, batch_size=cfg.data.batch_size)
        queries = [_Query(ObjObsData(feats[i]), class_ids[i]) for i in range(feats.size(0))]
    else:
        # Dataset mode.
        dataset = hydra.utils.instantiate(
            cfg.dataset, mode="test", transform=cfg.model.img_transform, method=None
        )
        features = extract_from_dataset(
            model, dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers
        )
        queries = features.query_observations()

    scorer = hydra.utils.instantiate(cfg.mapclover.scorer, mapLevelData=object_map.map_level_data)
    results = match_observations(queries, object_map, scorer, top_n=cfg.query.top_n)

    out_dir = cfg.paths.output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "matches.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {len(results)} query matches (top-{cfg.query.top_n}) to {out_file}")


if __name__ == "__main__":
    main()
