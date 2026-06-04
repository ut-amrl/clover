"""Baseline / ablation summary similarity: mean similarity over the set.

Ported from
``object-identification/map_object_representation/obj_rep_similarity_scorers/avg_obj_rep_similarity_scorer.py``.
Used for the "Average" baseline and the "Clustering, Avg Sim" ablation rows of the
paper's MapCLOVER table.
"""

from map.scorers.summary_func import SummaryFunc, SummaryFuncSimilarityScorer


class AvgSummaryFunc(SummaryFunc):
    def summarize_similarities(self, similarities, is_larger_better, queryObj, rep_obj_obs_data_list):
        assert len(similarities) > 0
        return sum(similarities) / len(similarities)


class AvgObjRepSimilarityScorer(SummaryFuncSimilarityScorer):
    def __init__(self, similarity_func, mapLevelData=None):
        super().__init__(
            similarity_func=similarity_func,
            summary_func=AvgSummaryFunc(),
            mapLevelData=mapLevelData,
        )
