"""Scorer that aggregates per-descriptor similarities with a summary function.

Ported from
``object-identification/map_object_representation/obj_rep_similarity_scorers/indep_obj_rep_similarity_scorer.py``.
Only the appearance-vector ``SummaryFuncSimilarityScorer`` path used by the paper
is kept (the object-level / style-weighted variants stay in the dev repo).

``compute_similarities`` returns ``{instance_id: score}``: for each instance, the
per-descriptor similarities to the query are aggregated by the configured
``SummaryFunc`` (max for MapCLOVER, mean for the avg baseline/ablation). Instances
with an empty representative set get the metric's worst similarity.
"""

from map.scorers.base import ObjRepSimilarityScorer


class SummaryFunc:
    def summarize_similarities(self, similarities, is_larger_better, queryObj, rep_obj_obs_data_list):
        raise NotImplementedError


class SummaryFuncSimilarityScorer(ObjRepSimilarityScorer):
    def __init__(self, similarity_func, summary_func, mapLevelData):
        super().__init__(mapLevelData)
        self.similarity_func = similarity_func
        self.summary_func = summary_func

    def compute_similarities(self, query_obj_obs_data, obj_rep_set_dict):
        sim_dict = {}
        for obj_key, rep_obj_obs_data_list in obj_rep_set_dict.items():
            if len(rep_obj_obs_data_list) == 0:
                sim_dict[obj_key] = self.similarity_func.get_worst_similarity()
            else:
                sim_dict[obj_key] = self._summarize_for_instance(
                    query_obj_obs_data, rep_obj_obs_data_list
                )
        return sim_dict

    def _summarize_for_instance(self, query_obj_obs_data, rep_obj_obs_data_list):
        query_vec = query_obj_obs_data.appearance_vec
        rep_vec_similarities = [
            self.similarity_func.compute_similarity(query_vec, rep.appearance_vec)
            for rep in rep_obj_obs_data_list
        ]
        return self.summary_func.summarize_similarities(
            rep_vec_similarities,
            self.similarity_func.is_larger_better(),
            query_obj_obs_data,
            rep_obj_obs_data_list,
        )

    def is_larger_better(self):
        return self.similarity_func.is_larger_better()
