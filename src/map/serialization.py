"""JSON (de)serialization for MapCLOVER object maps.

Ported from ``object-identification/map_object_representation/map_serializer.py``.
Custom objects are encoded as ``{"__custom_object__": "<name>", "_value": {...}}``
and reconstructed on load via each class's ``fromJsonDict``.
"""

import json

from map.base_types import ObjectMap, ObjObsData, ObjObsDataStyle
from map.observation_info import ObjObservationInfo


def getClassToEncodedNameDict():
    return {
        ObjObsData: "custom_ObjObsData",
        ObjObsDataStyle: "custom_ObjObsDataStyle",
        ObjectMap: "custom_ObjectMap",
        ObjObservationInfo: "custom_ObjObservationInfo",
    }


def getEncodedNameToClassDict():
    return {
        "custom_ObjObsData": ObjObsData,
        "custom_ObjObsDataStyle": ObjObsDataStyle,
        "custom_ObjectMap": ObjectMap,
        "custom_ObjObservationInfo": ObjObservationInfo,
    }


kCustomObjectEncodedName = "__custom_object__"


class ClassDeferringJsonEncoder(json.JSONEncoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.classToEncodedNameDict = getClassToEncodedNameDict()

    def default(self, obj):
        if type(obj) in self.classToEncodedNameDict:
            return {
                kCustomObjectEncodedName: self.classToEncodedNameDict[type(obj)],
                "_value": obj.toJsonDict(),
            }
        return super().default(obj)


def classDeferringDecoder(dct):
    if kCustomObjectEncodedName in dct:
        encodedName = dct[kCustomObjectEncodedName]
        if encodedName in getEncodedNameToClassDict():
            return getEncodedNameToClassDict()[encodedName].fromJsonDict(dct["_value"])
    return dct


def customJsonSaveToFile(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, cls=ClassDeferringJsonEncoder)


def customJsonReadFromFile(filename):
    with open(filename, "r") as f:
        loaded_data = json.load(f, object_hook=classDeferringDecoder)
    return loaded_data
