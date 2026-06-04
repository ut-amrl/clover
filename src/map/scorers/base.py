"""Base class for summary similarity functions (scorers).

Ported from
``object-identification/map_object_representation/obj_rep_similarity_scorers/obj_rep_similarity_scorer.py``.
"""


class ObjRepSimilarityScorer:
    def __init__(self, mapLevelData):
        pass

    def compute_similarities(self, query_obj_obs_data, rep_obj_obs_data_list):
        """Return a dict ``{instance_id: similarity_score}`` for one query."""
        raise NotImplementedError

    def is_larger_better(self):
        raise NotImplementedError
