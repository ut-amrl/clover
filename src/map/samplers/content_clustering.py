"""MapCLOVER summary function: k-means clustering of appearance descriptors.

Ported from
``object-identification/map_object_representation/obj_rep_samplers/content_clustering_obj_rep_sampler.py``.

For each instance with more than ``num_rep_per_obj`` observations, k-means is run
on the appearance descriptors and the cluster centers form the representative set
(the paper's ``f_sum``). Clustering uses appearance descriptors only, so no style
head is required.

Port fix: the development non-style branch returned the raw numpy cluster centers
from scikit-learn. That only ever ran with a style-capable model in the dev repo
(the style branch already converted to a tensor), so the numpy path was never
exercised. The public model is appearance-only, so we convert cluster centers to
float32 tensors here to match the descriptor dtype the scorers expect.
"""

import numpy as np
import torch
from sklearn.cluster import KMeans

from map.base_types import ObjObsData, ObjObsDataStyle
from map.samplers.base import IndepObjRepSetExtractor


class ContentClusteringObjRepSetExtractor(IndepObjRepSetExtractor):
    def __init__(self, random_seed, num_rep_per_obj):
        super().__init__()
        self.random_seed = random_seed
        self.num_rep_per_obj = num_rep_per_obj

    def narrowSelection(self, obj_class, obj_key, obj_obs_data):
        if len(obj_obs_data) <= self.num_rep_per_obj:
            return obj_obs_data
        return self.clusterForInstance(obj_obs_data)

    def clusterForInstance(self, obj_obs_data):
        appearance_vecs = torch.stack([obs.appearance_vec for obs in obj_obs_data])

        hasStyle = isinstance(obj_obs_data[0], ObjObsDataStyle)
        if hasStyle:
            style_vecs = torch.stack([obs.style_vec for obs in obj_obs_data])

        kmeans = KMeans(
            n_clusters=self.num_rep_per_obj,
            random_state=self.random_seed,
            n_init="auto",
        ).fit(appearance_vecs)

        if not hasStyle:
            return [
                ObjObsData(torch.from_numpy(center).float())
                for center in kmeans.cluster_centers_
            ]

        rep_set = []
        cluster_indices = kmeans.predict(appearance_vecs)
        for cluster_idx in range(self.num_rep_per_obj):
            matchingIndices = np.where(cluster_indices == cluster_idx)
            cluster_style_vecs = style_vecs[matchingIndices]
            clusterCenterTensor = torch.from_numpy(kmeans.cluster_centers_[cluster_idx]).float()
            styleCenterTensor = cluster_style_vecs.mean(dim=0)
            rep_set.append(ObjObsDataStyle(clusterCenterTensor, styleCenterTensor))
        return rep_set
