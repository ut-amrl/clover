"""Reproduce the paper's MapCLOVER table.

Extracts CLOVER descriptors once over the region-split test set, then averages
retrieval metrics over many route-based map/query sequence permutations (the
setup described in the paper: divide the region-test set into map vs query
sequences, averaged across permutations). Writes ``retrieval_metrics.csv``.

The default configuration is MapCLOVER (content clustering + closest/max cosine).
Reproduce the other table rows by swapping the sampler/scorer, e.g.::

    # MapCLOVER, sizes 5 and 10
    python src/reproduce_map_results.py ckpt_path=<region ckpt> mapclover.sampler.num_rep_per_obj=5
    python src/reproduce_map_results.py ckpt_path=<region ckpt> mapclover.sampler.num_rep_per_obj=10

    # Baselines / ablation
    python src/reproduce_map_results.py ckpt_path=... mapclover/sampler=random   mapclover.sampler.num_rep_per_obj=5
    python src/reproduce_map_results.py ckpt_path=... mapclover/sampler=single_avg mapclover/scorer=avg
    python src/reproduce_map_results.py ckpt_path=... mapclover/scorer=avg        mapclover.sampler.num_rep_per_obj=5
"""

import os

import hydra
from omegaconf import DictConfig

from map.evaluation import TOPKS
from map.feature_extraction import extract_from_dataset, load_feature_model
from map.rotating_eval import (
    generate_train_test_split_permutations,
    run_rotating_eval,
    select_permutations,
)
from utils.misc import seed_everything


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="mapclover/reproduce_map_results"
)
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

    all_permutations = generate_train_test_split_permutations(
        min_train_per_route=1,
        min_test_per_route=1,
        use_merged=cfg.use_merged_sequences,
    )
    permutations = select_permutations(all_permutations, cfg.max_permutations, seed=42)
    print(
        f"Using {len(permutations)} of {len(all_permutations)} permutations "
        f"(merged routes: {cfg.use_merged_sequences})"
    )

    sampler = hydra.utils.instantiate(cfg.mapclover.sampler)

    def make_scorer(map_level_data):
        return hydra.utils.instantiate(cfg.mapclover.scorer, mapLevelData=map_level_data)

    accumulator = run_rotating_eval(features, sampler, make_scorer, permutations)

    out_dir = cfg.paths.output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "retrieval_metrics.csv")
    accumulator.to_csv(out_file)

    all_meters = accumulator.meters["all"]
    print("\nMapCLOVER reproduction — 'all' breakout (averaged over permutations):")
    print(f"  avg observations/object in map: {all_meters['obs_per_obj_in_map'].avg:.2f}")
    for k in TOPKS:
        print(f"  Top@{k}: {all_meters[f'Top@{k}'].avg:.4f}")
    print(f"  avg rank: {all_meters['rank'].avg:.4f}")
    print(f"\nWrote metrics to {out_file}")


if __name__ == "__main__":
    main()
