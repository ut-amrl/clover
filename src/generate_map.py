"""Build and serialize a MapCLOVER object map from gallery observations.

Runs the trained CLOVER model over a CODa split, groups descriptors per object
instance, reduces each instance with the configured summary function (default:
content clustering = MapCLOVER), and writes the map to ``sampled_objs.json``.

Examples
--------
Default MapCLOVER map (content clustering, 5 representatives per object)::

    python src/generate_map.py \\
        ckpt_path=checkpoints/clover_coda_region.pth \\
        mapclover.sampler.num_rep_per_obj=5

Use a baseline summarizer instead::

    python src/generate_map.py ckpt_path=... mapclover/sampler=single_avg
"""

import os

import hydra
from omegaconf import DictConfig

from map.feature_extraction import extract_from_dataset, load_feature_model
from map.serialization import customJsonSaveToFile
from utils.misc import seed_everything


@hydra.main(version_base="1.3", config_path="../configs", config_name="mapclover/generate_map")
def main(cfg: DictConfig):
    for key, path in cfg.paths.items():
        cfg.paths[key] = hydra.utils.to_absolute_path(path)

    if cfg.get("seed") is not None:
        seed_everything(cfg.seed)

    model = load_feature_model(cfg)
    dataset = hydra.utils.instantiate(
        cfg.dataset, mode="test", transform=cfg.model.img_transform, method=None
    )
    features = extract_from_dataset(
        model, dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers
    )

    sampler = hydra.utils.instantiate(cfg.mapclover.sampler)
    object_map = sampler.getRepresentativeSet(features.build_object_map())

    out_dir = cfg.paths.output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "sampled_objs.json")
    customJsonSaveToFile(out_file, object_map)

    num_instances = sum(len(d) for d in object_map.objects_by_class_by_id.values())
    print(f"Wrote object map with {num_instances} instances to {out_file}")


if __name__ == "__main__":
    main()
