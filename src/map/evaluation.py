"""Evaluation: retrieval metrics for matching queries against an object map.

Wraps the :mod:`map.matching` ranking primitive with ground-truth comparison.
Ported from the metric logic of the development repo's ``MapRetrievalEvaluator``
(``generate_and_map_retrieval_test_rotating_map_seq.py``), trimmed to the metrics
the paper's MapCLOVER table reports.

Metrics are accumulated into per-breakout-group :class:`AverageMeter` objects so a
caller (the reproduction harness) can average across many map/query permutations.
Breakout groups follow the dev convention: ``all``, ``weather_<id>`` (one per
weather), and ``class_<id>`` (one per class).
"""

import os

from map.matching import score_and_rank
from utils.misc import AverageMeter

TOPKS = [1, 5, 10]
K_OBS_PER_OBJ = "obs_per_obj_in_map"


def metric_names():
    return (
        ["rank"]
        + [f"Top@{k}" for k in TOPKS]
        + ["num_reference_instance", K_OBS_PER_OBJ]
    )


def breakout_groups(class_ids, weather_ids):
    groups = ["all"]
    groups += [f"weather_{int(w)}" for w in weather_ids]
    groups += [f"class_{int(c)}" for c in class_ids]
    return groups


class MetricAccumulator:
    """Holds an :class:`AverageMeter` per (breakout group, metric)."""

    def __init__(self, groups):
        self.groups = groups
        self.meters = {g: {m: AverageMeter() for m in metric_names()} for g in groups}

    def update_obs_per_obj(self, object_map):
        """Record observations-per-object for the map (paper task-difficulty stat).

        Mirrors the dev behavior: each object's observation count is added to the
        ``all`` group, every ``weather_*`` group, and its own ``class_*`` group.
        """
        num_per_class = object_map.process_stats.get("numPerClusterByClass", {})
        for class_id, obs_by_obj in num_per_class.items():
            for num_obs in obs_by_obj.values():
                for group in self.groups:
                    if (
                        group == "all"
                        or group.startswith("weather_")
                        or group == f"class_{class_id}"
                    ):
                        self.meters[group][K_OBS_PER_OBJ].update(num_obs)

    def update_query(self, query, rank, num_reference_instance):
        """Update rank / Top@k / reference-count metrics for one query."""
        applicable = ["all", f"weather_{query.weather}", f"class_{query.class_id}"]
        for group in applicable:
            if group not in self.meters:
                continue
            meters = self.meters[group]
            meters["rank"].update(rank)
            meters["num_reference_instance"].update(num_reference_instance)
            for k in TOPKS:
                if k > num_reference_instance:
                    continue
                meters[f"Top@{k}"].update(float(rank <= k))

    def to_csv(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(",".join(["metric"] + self.groups) + "\n")
            for metric in metric_names():
                row = [metric]
                for group in self.groups:
                    row.append(f"{self.meters[group][metric].avg:.4f}")
                f.write(",".join(row) + "\n")


def evaluate_queries(queries, object_map, scorer, accumulator: MetricAccumulator):
    """Rank each query's true instance and update ``accumulator``.

    A query is skipped if its instance is not present in the map (i.e. the
    instance had no observation on the gallery side of the split).
    """
    accumulator.update_obs_per_obj(object_map)
    for query in queries:
        rep_dict = object_map.objects_by_class_by_id.get(query.class_id, {})
        ranked = score_and_rank(query.obj_obs_data, rep_dict, scorer)
        ranked_instances = [instance_id for instance_id, _ in ranked]
        if query.instance_id not in ranked_instances:
            continue
        rank = ranked_instances.index(query.instance_id) + 1
        accumulator.update_query(query, rank, num_reference_instance=len(ranked_instances))
