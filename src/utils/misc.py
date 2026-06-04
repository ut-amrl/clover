import os
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from rich import print as rprint


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def load_model(model, ckpt_path):
    rprint(f"==> Loading model from {ckpt_path}")
    try:
        # weights_only=False: released checkpoints (saved by the development
        # repo) embed an OmegaConf config object under "cfg", which PyTorch
        # >= 2.6 refuses to unpickle under the new weights_only=True default.
        # These are trusted, locally-staged checkpoint files.
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # Accept either "net" (this repo's save_model envelope) or "model"
        # (the development repo at object-identification/ uses this name for
        # the same underlying state_dict). The two repos chose different
        # top-level keys; the contents are otherwise identical.
        net_sd = ckpt.get("net", ckpt.get("model"))
        if net_sd is None:
            raise KeyError(
                f"checkpoint at {ckpt_path} has no 'net' or 'model' state-dict key"
            )
        model.net.load_state_dict(net_sd)
        # Optimizer/scheduler state is optional: released inference checkpoints
        # ship net weights only (no "optimizer"/"scheduler" entries, or None).
        # Only restore them when both the model has the attribute and the
        # checkpoint actually carries the state.
        if hasattr(model, "optimizer") and ckpt.get("optimizer") is not None:
            model.optimizer.load_state_dict(ckpt["optimizer"])
        if hasattr(model, "scheduler") and ckpt.get("scheduler") is not None:
            model.scheduler.load_state_dict(ckpt["scheduler"])
        if "cfg" in ckpt:
            model.cfg = OmegaConf.create(ckpt["cfg"])
    except Exception as e:
        rprint(f"Error loading model: {e}")
        raise e


def save_model(model, epoch, cfg, ckpt_path):
    rprint(f"==> Saving model to {ckpt_path}")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    state = {
        "net": model.net.state_dict(),
        "optimizer": model.optimizer.state_dict() if hasattr(model, "optimizer") else None,
        "scheduler": model.scheduler.state_dict() if hasattr(model, "scheduler") else None,
        "epoch": epoch,
        "cfg": OmegaConf.to_container(cfg, resolve=True),  # <- convert to dict
    }
    torch.save(state, ckpt_path)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
