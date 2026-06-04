"""Baseline summary function: keep a random subset of observations.

Ported from
``object-identification/map_object_representation/obj_rep_samplers/random_obj_rep_sampler.py``.
"""

import random

from map.samplers.base import IndepObjRepSetExtractor


class RandObjRepSetExtractor(IndepObjRepSetExtractor):
    def __init__(self, random_seed, num_rep_per_obj):
        super().__init__()
        self.random_seed = random_seed
        self.num_rep_per_obj = num_rep_per_obj

    def getRepresentativeSet(self, obj_map):
        # Seed once per map build so the sampled set is reproducible.
        random.seed(self.random_seed)
        return super().getRepresentativeSet(obj_map)

    def narrowSelection(self, obj_class, obj_key, obj_obs_data):
        if len(obj_obs_data) <= self.num_rep_per_obj:
            return obj_obs_data
        return random.sample(obj_obs_data, self.num_rep_per_obj)
