"""Run the public CLOVER model to produce per-observation descriptors.

Two input modes, both batched:

- **Dataset mode** (:func:`extract_from_dataset`): iterate a ``CODataset`` and run
  ``model.forward(batch, mode="eval")``. Used by map generation and the
  reproduction harness.
- **Image+bbox mode** (:func:`extract_from_images`): bring-your-own image + xyxy
  bounding boxes (e.g. from an off-the-shelf detector). Crops are produced by the
  existing ``TransformCLOVER`` eval pipeline and run through
  ``model.net(x, use_head=False)`` — the same batched pattern as
  ``scripts/extract_embeddings.py``. Used for inference on arbitrary images.

This replaces the development repo's ``ObjectObsDataGenerator`` /
``loadFeatureModel`` / ``createDataLoader``, whose dataset return signature,
``style_length`` attribute, and ``ckpt["model"]`` state-dict key do not match the
public repo. The public model is appearance-only, so every observation becomes an
:class:`map.base_types.ObjObsData`.
"""

from dataclasses import dataclass

import cv2
import hydra
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from map.base_types import ObjectMap, ObjObsData
from utils.misc import load_model


@dataclass
class QueryObservation:
    """A single query observation plus the metadata needed for evaluation."""

    obj_obs_data: ObjObsData
    class_id: int
    instance_id: int
    sequence: int
    weather: int


def load_feature_model(cfg):
    """Instantiate the CLOVER model, load the checkpoint, and move it to GPU."""
    model = hydra.utils.instantiate(cfg.model)
    if cfg.get("ckpt_path"):
        load_model(model, cfg.ckpt_path)
    if not torch.cuda.is_available():
        raise ValueError("There is no GPU available.")
    model.net = model.net.cuda()
    model.net.eval()
    return model


def feat_dim(model):
    return model.net.feat_dim


@dataclass
class ExtractedFeatures:
    """Per-observation descriptors with aligned metadata (all length ``N``)."""

    features: torch.Tensor  # (N, D)
    classes: torch.Tensor  # (N,)
    instances: torch.Tensor  # (N,) unique instance label
    sequences: torch.Tensor  # (N,)
    weathers: torch.Tensor  # (N,)

    def build_object_map(self, sequence_filter=None) -> ObjectMap:
        """Group observations into ``{class: {instance: [ObjObsData, ...]}}``.

        If ``sequence_filter`` is given (a set/collection of sequence ids), only
        observations from those sequences are included — used to form the
        gallery/map side of a map-vs-query split in memory.
        """
        objects_by_class_by_id = {}
        for i in range(self.features.size(0)):
            seq = int(self.sequences[i])
            if sequence_filter is not None and seq not in sequence_filter:
                continue
            class_id = int(self.classes[i])
            instance_id = int(self.instances[i])
            objects_by_class_by_id.setdefault(class_id, {}).setdefault(instance_id, []).append(
                ObjObsData(self.features[i])
            )
        return ObjectMap(objects_by_class_by_id)

    def query_observations(self, sequence_filter=None):
        """Return a list of :class:`QueryObservation` (optionally sequence-filtered)."""
        observations = []
        for i in range(self.features.size(0)):
            seq = int(self.sequences[i])
            if sequence_filter is not None and seq not in sequence_filter:
                continue
            observations.append(
                QueryObservation(
                    obj_obs_data=ObjObsData(self.features[i]),
                    class_id=int(self.classes[i]),
                    instance_id=int(self.instances[i]),
                    sequence=seq,
                    weather=int(self.weathers[i]),
                )
            )
        return observations

    def unique_sequences(self):
        return sorted({int(s) for s in self.sequences.tolist()})


@torch.no_grad()
def extract_from_dataset(model, dataset, batch_size=64, num_workers=4) -> ExtractedFeatures:
    """Compute descriptors for every observation in a ``CODataset``."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    n = len(dataset)
    features = torch.zeros((n, feat_dim(model)), dtype=torch.float)
    classes = torch.zeros(n, dtype=torch.long)
    instances = torch.zeros(n, dtype=torch.long)
    sequences = torch.zeros(n, dtype=torch.long)
    weathers = torch.zeros(n, dtype=torch.long)

    curr = 0
    for batch in tqdm(loader, desc="extracting descriptors"):
        bsz = batch["label"].size(0)
        features[curr : curr + bsz] = model.forward(batch, mode="eval").cpu()
        instances[curr : curr + bsz] = batch["label"]
        classes[curr : curr + bsz] = batch["class"]
        sequences[curr : curr + bsz] = batch["sequence"]
        weathers[curr : curr + bsz] = batch["weather"]
        curr += bsz

    return ExtractedFeatures(features, classes, instances, sequences, weathers)


def _load_image_rgb(image_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def extract_from_images(model, items, transform, batch_size=32) -> torch.Tensor:
    """Compute descriptors for a list of ``(image, xyxy_bbox)`` inputs.

    ``items`` is an iterable of ``(image, bbox)`` where ``image`` is either a path
    or an HxWx3 RGB ``numpy`` array and ``bbox`` is ``[x1, y1, x2, y2]`` in pixels.
    ``transform`` is a ``TransformCLOVER`` instance (used in eval mode). Returns an
    ``(N, D)`` descriptor tensor aligned with ``items``.
    """
    all_features = []
    batch_imgs = []

    def flush():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).cuda(non_blocking=True)
        all_features.append(model.net(x, use_head=False).cpu())
        batch_imgs.clear()

    for image, bbox in tqdm(items, desc="extracting descriptors (image+bbox)"):
        img = _load_image_rgb(image) if isinstance(image, (str, bytes)) else image
        # TransformCLOVER(img, bbox, mode="eval") -> crop+resize+normalize tensor
        batch_imgs.append(transform(img=img, bbox=bbox, mode="eval"))
        if len(batch_imgs) >= batch_size:
            flush()
    flush()

    if not all_features:
        return torch.empty((0, feat_dim(model)), dtype=torch.float)
    return torch.cat(all_features, dim=0)
