"""MapCLOVER summary similarity: max similarity over the representative set.

Ported from
``object-identification/map_object_representation/obj_rep_similarity_scorers/closest_obj_rep_similarity_scorer.py``.
``s_sum(h, y_i) = max_{r in y_i} s(h, r)`` (paper Eq. for the summary similarity
function).
"""

from map.scorers.summary_func import SummaryFunc, SummaryFuncSimilarityScorer


class ClosestSummaryFunc(SummaryFunc):
    def summarize_similarities(self, similarities, is_larger_better, queryObj, rep_obj_obs_data_list):
        return max(similarities) if is_larger_better else min(similarities)


class ClosestObjRepSimilarityScorer(SummaryFuncSimilarityScorer):
    def __init__(self, similarity_func, mapLevelData=None):
        super().__init__(
            similarity_func=similarity_func,
            summary_func=ClosestSummaryFunc(),
            mapLevelData=mapLevelData,
        )
