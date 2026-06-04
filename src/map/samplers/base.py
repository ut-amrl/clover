"""Base classes for representation summary functions (samplers).

Ported from ``object-identification/map_object_representation/obj_rep_samplers/obj_rep_sampler.py``
(the extractor classes; the data classes moved to ``map.base_types``).

``IndepObjRepSetExtractor`` reduces each instance independently via
``narrowSelection``. The style-similarity statistics block only runs when the
observations carry style descriptors (``ObjObsDataStyle``); the public
appearance-only pipeline never produces those, so that block stays inert here.
"""

import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm

from map.base_types import ObjectMap, ObjObsDataStyle


class ObjRepSetExtractor:
    def __init__(self):
        pass

    def getRepresentativeSet(self, obj_map):
        raise NotImplementedError


class IndepObjRepSetExtractor(ObjRepSetExtractor):
    """Reduce each object instance independently via ``narrowSelection``.

    Records the number of observations that formed each object's representative
    set in ``process_stats["numPerClusterByClass"]`` (this is the quantity the
    paper reports as the average observations per object forming the map).
    """

    def __init__(self):
        pass

    def getRepresentativeSet(self, obj_map):
        allData = {}
        numPerClusterByClass = {}

        stylePresent = False
        styleLen = 0
        numObs = 0

        for obj_class, obj_obs_data_dict in obj_map.objects_by_class_by_id.items():
            rep_set_dict_for_class = {}
            numPerClusterForClass = {}
            for obj_key, obj_obs_data in obj_obs_data_dict.items():
                rep_set = []
                if not (len(obj_obs_data) == 0):
                    if (not stylePresent) and (isinstance(obj_obs_data[0], ObjObsDataStyle)):
                        stylePresent = True
                        styleLen = len(obj_obs_data[0].style_vec)
                    numObs += len(obj_obs_data)
                    rep_set = self.narrowSelection(obj_class, obj_key, obj_obs_data)
                rep_set_dict_for_class[obj_key] = rep_set
                numPerClusterForClass[obj_key] = len(obj_obs_data)

            allData[obj_class] = rep_set_dict_for_class
            numPerClusterByClass[obj_class] = numPerClusterForClass

        processStats = {"numPerClusterByClass": numPerClusterByClass}
        mapLevelData = {}

        # Style-similarity statistics (only when style descriptors are present).
        # Inert in the public appearance-only pipeline.
        if stylePresent:
            style_sims = torch.zeros(int(numObs * (numObs - 1) / 2))
            allStyle = torch.zeros(numObs, styleLen)
            currStart = 0
            for _, obj_obs_data_dict in obj_map.objects_by_class_by_id.items():
                for _, obj_obs_data in obj_obs_data_dict.items():
                    for obj_obs in obj_obs_data:
                        allStyle[currStart] = obj_obs.style_vec
                        currStart += 1

            styleSimIdx = 0
            for i in tqdm(range(numObs), leave=False, disable=not sys.stderr.isatty()):
                for j in range(i + 1, numObs):
                    style_sims[styleSimIdx] = F.cosine_similarity(allStyle[i], allStyle[j], dim=0)
                    styleSimIdx += 1

            mapLevelData = {
                "minStyleSim": torch.min(style_sims).item(),
                "maxStyleSim": torch.max(style_sims).item(),
                "meanStyleSim": torch.mean(style_sims).item(),
                "stdStyleSim": torch.std(style_sims).item(),
                "lowerQuartileStyleSim": torch.quantile(style_sims, 0.25).item(),
                "upperQuartileStyleSim": torch.quantile(style_sims, 0.75).item(),
                "p10StyleSim": torch.quantile(style_sims, 0.1).item(),
                "p90StyleSim": torch.quantile(style_sims, 0.9).item(),
                "medianStyleSim": torch.median(style_sims).item(),
            }

        return ObjectMap(allData, map_level_data=mapLevelData, process_stats=processStats)

    def narrowSelection(self, obj_class, obj_key, obj_obs_data):
        raise NotImplementedError
