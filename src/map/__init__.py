"""MapCLOVER: summarize CLOVER descriptors per object instance into a compact
object map and match incoming observations against the summaries.

The headline method (paper Table "Performance of MapCLOVER and baselines") is
k-means clustering of CLOVER descriptors per instance (cluster centers form the
representative set) scored with max ("closest") cosine similarity. Random
sampling and single-averaging are baselines.

Import submodules directly (e.g. ``from map.samplers.content_clustering import
ContentClusteringObjRepSetExtractor``) rather than ``import map`` so the builtin
``map`` is never shadowed.
"""
