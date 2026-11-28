"""Data loading for training: cached uint8 images resident on the device, normalisation, GPU augmentation, labels.

`load_bundle(image_size, device)` returns a `Bundle` with, per split ("train", "val_open", "val_guarded", "audit",
"official_valid"), the whole uint8 image tensor on `device`, the manifest rows and the raw 5-task labels.

Labels (docs/01): TRAINING targets use the config's uncertainty policy (+ label smoothing); EVALUATION targets
(val, audit, official_valid) always use policy "zeros" and no smoothing, so every arm is scored identically.
Augmentation never flips horizontally (chest anatomy is lateralised).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.config import PATHS
from src.labels import COMPETITION_TASKS, apply_uncertainty_policy

SPLITS = ("train", "val_open", "val_guarded", "audit", "official_valid")


def manifest_sha(manifest: pd.DataFrame) -> str:
    """Same recipe as scripts/cache_images.py::manifest_sha."""
    return hashlib.sha256(manifest[["Path", "split"]].to_csv(index=False).encode()).hexdigest()


@dataclass
class SplitData:
    name: str
    idx: np.ndarray            # manifest row indices (also rows of the cache arrays)
    x: torch.Tensor            # uint8 [N, H, W] on the device
    rows: pd.DataFrame         # manifest rows (reset index)
    raw: pd.DataFrame          # raw 5-task labels (1 / 0 / -1 / NaN)
    eval_y: torch.Tensor = field(default=None)  # [N, 5] float32, policy "zeros", on the device

    def __len__(self) -> int:
        return len(self.idx)


@dataclass
class Bundle:
    image_size: int
    device: torch.device
    mean: float
    std: float
    splits: dict[str, SplitData]
    tasks: list[str] = field(default_factory=lambda: list(COMPETITION_TASKS))


def load_bundle(image_size: int, device) -> Bundle:
    device = torch.device(device)
    manifest = pd.read_parquet(PATHS.interim / "subset_manifest.parquet")
    meta = json.loads((PATHS.processed / "cache_meta.json").read_text())
    if meta["manifest_sha256"] != manifest_sha(manifest):
        raise RuntimeError("image cache was built from a different manifest (sha mismatch); rebuild with "
                           "scripts/cache_images.py")
    if image_size not in meta["sizes"]:
        raise ValueError(f"no cache for image_size={image_size}; available {meta['sizes']}")
    arr = np.load(PATHS.processed / f"images_{image_size}.npy", mmap_mode="r")
    if arr.shape[0] != len(manifest):
        raise RuntimeError("cache array length does not match manifest")

    splits: dict[str, SplitData] = {}
    for name in SPLITS:
        idx = np.flatnonzero((manifest["split"] == name).to_numpy())
        rows = manifest.iloc[idx].reset_index(drop=True)
        raw = rows[COMPETITION_TASKS].copy()
        x = torch.from_numpy(np.ascontiguousarray(arr[idx])).to(device)
        y, _ = apply_uncertainty_policy(raw, "zeros")
        splits[name] = SplitData(name, idx, x, rows, raw, torch.from_numpy(y).to(device))

    # normalisation constants from TRAIN pixels only
    tr = np.ascontiguousarray(arr[splits["train"].idx])
    n = tr.size
    mean = float(tr.sum(dtype=np.float64) / n) / 255.0
    return Bundle(image_size, device, mean, math.sqrt(_chunk_var(tr, mean)), splits)


def _chunk_var(tr: np.ndarray, mean: float, chunk: int = 2000) -> float:
    acc = 0.0
    for i in range(0, len(tr), chunk):
        acc += float(((tr[i:i + chunk].astype(np.float64) / 255.0 - mean) ** 2).sum())
    return acc / tr.size


def normalise(x_uint8: torch.Tensor, bundle: Bundle) -> torch.Tensor:
    """uint8 [B,H,W] -> float [B,1,H,W], (x/255 - mean)/std."""
    return ((x_uint8.float() / 255.0 - bundle.mean) / bundle.std).unsqueeze(1)


def augment(x: torch.Tensor, strength: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """GPU augmentation of x in [0,1], shape [B,1,H,W]; `strength` s in [0,1] scales every jitter.

    Random affine (rotation +-10*s deg, translation +-0.06*s of the size, scale 1 +- 0.10*s) then brightness
    +-0.2*s and contrast x(1 +- 0.2*s). No horizontal flips. s == 0 returns the input unchanged. Random numbers
    come from the CPU generator `gen` (so runs are reproducible on every device).
    """
    s = float(strength)
    if s <= 0.0:
        return x
    B = x.shape[0]
    dev = x.device

    def u(lo: float, hi: float) -> torch.Tensor:  # uniform [B] on CPU -> device
        return (torch.rand(B, generator=gen) * (hi - lo) + lo).to(dev)

    ang = u(-10.0 * s, 10.0 * s) * math.pi / 180.0
    sc = u(1.0 - 0.10 * s, 1.0 + 0.10 * s)
    tx, ty = u(-0.06 * s, 0.06 * s) * 2.0, u(-0.06 * s, 0.06 * s) * 2.0  # grid coords span [-1, 1]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc  # sampling grid: zoom in when sc > 1
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)  # [B,2,3]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    bright = u(-0.2 * s, 0.2 * s).view(B, 1, 1, 1)
    contrast = u(1.0 - 0.2 * s, 1.0 + 0.2 * s).view(B, 1, 1, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * contrast + m + bright).clamp_(0.0, 1.0)


def training_labels(split: SplitData, policy: str, label_smoothing: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Training targets (policy + smoothing y*(1-eps)+0.5*eps) and loss mask, both [N,5] float32 on device."""
    y, mask = apply_uncertainty_policy(split.raw, policy)
    y = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return torch.from_numpy(y.astype("float32")).to(device), torch.from_numpy(mask).to(device)


if __name__ == "__main__":
    dev = torch.device("cpu")
    b = load_bundle(64, dev)
    print({k: len(v) for k, v in b.splits.items()}, f"mean={b.mean:.4f} std={b.std:.4f}")
    x = b.splits["val_open"].x[:8].float().unsqueeze(1) / 255.0
    assert torch.equal(augment(x, 0.0), x)
    g = torch.Generator().manual_seed(0)
    a = augment(x, 1.0, g)
    assert a.shape == x.shape and float(a.min()) >= 0 and float(a.max()) <= 1 and not torch.equal(a, x)
    y, m = training_labels(b.splits["train"], "ignore", 0.1, dev)
    assert y.shape == (len(b.splits["train"]), 5) and m.min() == 0
    print("src.data self-test passed")
