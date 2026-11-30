"""Time ONE training epoch of cnn4 @ 128 px on the full 22k train split (DEFAULT_CONFIG), plus the eval pass.

    python scripts/time_epoch.py [--device auto]

A short untimed warm-up trial runs first (kernel compilation / cudnn autotune). Appends a row to
outputs/tables/epoch_timing.csv. Gate: an epoch far above ~60 s means the tuning budget will not fit on this GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from src.config import PATHS  # noqa: E402
from src.data import load_bundle  # noqa: E402
from src.search_space import DEFAULT_CONFIG, FIXED_TRAINING  # noqa: E402
from src.train import device_label, pick_device, train_trial  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()
    device = pick_device(args.device)
    arch, size = FIXED_TRAINING["architecture"], FIXED_TRAINING["image_size"]
    bundle = load_bundle(size, device)
    kw = dict(arch=arch, image_size=size, seed=0, bundle=bundle, device=device)
    train_trial(DEFAULT_CONFIG, epochs=1, limit_train=512, **kw)  # warm-up, untimed
    res = train_trial(DEFAULT_CONFIG, epochs=1, **kw)
    ep = res["per_epoch"][0]
    print(f"{device_label(device)}: train epoch {ep['epoch_seconds']:.1f}s, eval pass {ep['eval_seconds']:.1f}s "
          f"(val AUROC {ep['val_mean_auroc']:.4f})")
    row = pd.DataFrame([{"device": device_label(device), "train_seconds": round(ep["epoch_seconds"], 2),
                         "eval_seconds": round(ep["eval_seconds"], 2), "date": time.strftime("%Y-%m-%d")}])
    PATHS.tables.mkdir(parents=True, exist_ok=True)
    path = PATHS.tables / "epoch_timing.csv"
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"appended to {path}")


if __name__ == "__main__":
    main()
