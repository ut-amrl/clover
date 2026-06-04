"""Lightweight per-observation metadata wrapper.

Ported from ``object-identification/map_object_representation/obj_observation_info.py``.
Registered with the serializer so it can be persisted alongside object maps. The
public pipeline carries query metadata (class/instance/sequence/weather) in plain
tensors during matching/evaluation; this class is kept for serialization
compatibility.
"""

import torch


def _to_scalar(value):
    """Return a Python scalar from an int/float or a 0-d / 1-element tensor."""
    if isinstance(value, torch.Tensor):
        return value.item()
    return value


class ObjObservationInfo:
    def __init__(self, instance_id, class_id, sequence, vector):
        self.class_id = class_id
        self.instance_id = instance_id
        self.sequence = sequence
        self.vector = vector

    def toJsonDict(self):
        return {
            "class_id": _to_scalar(self.class_id),
            "instance_id": _to_scalar(self.instance_id),
            "sequence": _to_scalar(self.sequence),
            "vector": self.vector.tolist() if isinstance(self.vector, torch.Tensor) else self.vector,
        }

    @staticmethod
    def fromJsonDict(jsonDict):
        return ObjObservationInfo(
            jsonDict["instance_id"],
            jsonDict["class_id"],
            jsonDict["sequence"],
            torch.tensor(jsonDict["vector"]),
        )
