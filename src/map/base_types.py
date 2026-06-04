"""Core data classes for MapCLOVER object maps.

Ported from the development repo
(``object-identification/map_object_representation/obj_rep_samplers/obj_rep_sampler.py``).
The development file bundled these data classes together with the sampler base
classes; here they live in their own module so the scorers and serializer can
import them without pulling in the sampler machinery.

The released public CLOVER model produces only an appearance/content descriptor,
so the appearance-only ``ObjObsData`` is what the ported pipeline uses.
``ObjObsDataStyle`` is retained for forward compatibility with a future
style-capable checkpoint and for round-tripping style maps; it is not produced
by any current public code path.
"""

import torch


class ObjObsData:
    """A single object observation: one appearance/content descriptor."""

    def __init__(self, appearance_vec):
        self.appearance_vec = appearance_vec

    def toJsonDict(self):
        return {"appearance_vec": self.appearance_vec.tolist()}

    @staticmethod
    def fromJsonDict(jsonDict):
        return ObjObsData(torch.Tensor(jsonDict["appearance_vec"]))


class ObjObsDataStyle(ObjObsData):
    """An observation carrying both an appearance and a style descriptor.

    Dormant in the public (appearance-only) pipeline — retained so style maps can
    still be (de)serialized if a style-capable model is added later.
    """

    def __init__(self, appearance_vec, style_vec):
        super().__init__(appearance_vec)
        self.style_vec = style_vec

    def toJsonDict(self):
        attributesDict = super().toJsonDict()
        attributesDict["style_vec"] = self.style_vec.tolist()
        return attributesDict

    @staticmethod
    def fromJsonDict(jsonDict):
        return ObjObsDataStyle(
            torch.Tensor(jsonDict["appearance_vec"]),
            torch.Tensor(jsonDict["style_vec"]),
        )


class ObjectMap:
    """A map of summarized object instances.

    ``objects_by_class_by_id`` is a nested dict ``{class_id: {instance_id:
    [ObjObsData, ...]}}``. ``map_level_data`` holds optional map-wide statistics
    (e.g. style-similarity stats, only populated for style maps). ``process_stats``
    holds bookkeeping such as the number of observations per object that formed
    the map.
    """

    def __init__(self, objects_by_class_by_id, map_level_data={}, process_stats={}):
        self.objects_by_class_by_id = objects_by_class_by_id
        self.map_level_data = map_level_data
        self.process_stats = process_stats

    def toJsonDict(self):
        return {
            "obj_map_data": self.objects_by_class_by_id,
            "map_level_data": self.map_level_data,
            "process_stats": self.process_stats,
        }

    @staticmethod
    def fromJsonDict(jsonDict):
        return ObjectMap(
            {
                int(serKey): {
                    int(innerDictKey): innerDictVal
                    for innerDictKey, innerDictVal in serVal.items()
                }
                for serKey, serVal in jsonDict["obj_map_data"].items()
            },
            map_level_data=jsonDict["map_level_data"],
            process_stats=jsonDict["process_stats"],
        )
