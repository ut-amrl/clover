"""Per-descriptor similarity functions.

Ported from
``object-identification/map_object_representation/obj_rep_similarity_scorers/similarity_funcs.py``.
Only the appearance-vector metrics used by the paper are kept; the debug
``RandomSimilarity`` and the style/uncertainty-aware object-similarity variants
are left in the development repo. MapCLOVER uses cosine similarity to align with
the CLOVER training objective.
"""

import torch
import torch.nn.functional as F


class SimilarityFunc:
    def __init__(self):
        pass

    def get_worst_similarity(self):
        raise NotImplementedError

    def is_larger_better(self):
        raise NotImplementedError

    def compute_similarity(self, query_vec, rep_vec):
        raise NotImplementedError


class CosineSimilarity(SimilarityFunc):
    def get_worst_similarity(self):
        return -1

    def is_larger_better(self):
        return True

    def compute_similarity(self, query_vec, rep_vec):
        return F.cosine_similarity(query_vec, rep_vec, dim=-1)


class EuclideanSimilarity(SimilarityFunc):
    def get_worst_similarity(self):
        return float("inf")

    def is_larger_better(self):
        return False

    def compute_similarity(self, query_vec, rep_vec):
        return torch.norm(query_vec - rep_vec, dim=-1)
