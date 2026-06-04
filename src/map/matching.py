"""Inference: match query observations against an object map (no ground truth).

This is the reusable scoring primitive shared by the inference entry point
(``query_map.py``) and the evaluation harness. Given a query descriptor and a
per-instance representative set, it produces a ranked list of
``(instance_id, score)`` candidates.

Ported from the ranking logic of the development repo's ``MapRetrievalEvaluator``
(``generate_and_map_retrieval_test_rotating_map_seq.py``), separated from the
metric computation so it can run without ground-truth labels.
"""


def merge_all_classes(object_map):
    """Flatten an :class:`map.base_types.ObjectMap` into one ``{instance: reps}``
    dict across all classes. Instance ids are globally unique in CODa maps, so
    this is safe — used when a query's class is unknown."""
    merged = {}
    for rep_dict in object_map.objects_by_class_by_id.values():
        merged.update(rep_dict)
    return merged


def score_and_rank(query_obs_data, rep_dict, scorer):
    """Return ``[(instance_id, score), ...]`` best-match first.

    ``rep_dict`` maps ``instance_id -> [ObjObsData, ...]`` (one instance's
    representative set). Empty ``rep_dict`` yields an empty list.
    """
    if not rep_dict:
        return []
    similarities = scorer.compute_similarities(query_obs_data, rep_dict)
    descending = scorer.is_larger_better()
    ranked = [(instance_id, float(score)) for instance_id, score in similarities.items()]
    ranked.sort(key=lambda kv: kv[1], reverse=descending)
    return ranked


def match_observations(queries, object_map, scorer, top_n=5):
    """Match a list of query observations against ``object_map``.

    Each query is matched against its own class's instances when it carries a
    ``class_id``; otherwise it is matched against all instances. Returns a list of
    ``{"query_index", "class_id", "matches": [{"instance_id", "score"}, ...]}``.
    """
    merged = None
    results = []
    for query_index, query in enumerate(queries):
        class_id = getattr(query, "class_id", None)
        if class_id is not None:
            rep_dict = object_map.objects_by_class_by_id.get(class_id, {})
        else:
            if merged is None:
                merged = merge_all_classes(object_map)
            rep_dict = merged

        ranked = score_and_rank(query.obj_obs_data, rep_dict, scorer)
        results.append(
            {
                "query_index": query_index,
                "class_id": class_id,
                "matches": [
                    {"instance_id": instance_id, "score": score}
                    for instance_id, score in ranked[:top_n]
                ],
            }
        )
    return results
