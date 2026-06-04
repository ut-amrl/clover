"""Baseline summary function: average all observations into one descriptor.

Ported from
``object-identification/map_object_representation/obj_rep_samplers/single_avg_obj_rep_sampler.py``.
"""

from map.base_types import ObjObsData, ObjObsDataStyle
from map.samplers.base import IndepObjRepSetExtractor


class SingleAvgObjRepSetExtractor(IndepObjRepSetExtractor):
    def __init__(self):
        super().__init__()

    def narrowSelection(self, obj_class, obj_key, obj_obs_data):
        appearance_vec = sum(obs.appearance_vec for obs in obj_obs_data) / len(obj_obs_data)

        # ObjObsDataStyle is a subclass of ObjObsData, so check it first.
        if isinstance(obj_obs_data[0], ObjObsDataStyle):
            style_vec = sum(obs.style_vec for obs in obj_obs_data) / len(obj_obs_data)
            return [ObjObsDataStyle(appearance_vec, style_vec)]
        elif isinstance(obj_obs_data[0], ObjObsData):
            return [ObjObsData(appearance_vec)]
        else:
            raise TypeError("Unknown type of obj_obs_data")
