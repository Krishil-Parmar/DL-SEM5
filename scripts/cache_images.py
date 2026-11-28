"""Phase 1: decode every manifest image once into grayscale uint8 arrays at 128 px and 64 px.

    python scripts/cache_images.py --source ~/Downloads/archive.zip

Row i of each array is row i of data/interim/subset_manifest.parquet. The whole image is resized to a square
(no crop), so nothing at the edges (costophrenic angles, devices) is cut off.

Writes
  data/processed/images_128.npy   [N, 128, 128] uint8  (~0.5 GB for 32k images; np.load(..., mmap_mode="r"))
  data/processed/images_64.npy    [N, 64, 64]   uint8  (for the Dense/MLP baseline, M1)
  data/processed/cache_meta.json  N, sizes, manifest sha256 (training refuses a cache from another manifest)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chexpert_io import ChexpertSource  # noqa: E402
from src.config import PATHS  # noqa: E402

SIZES = (128, 64)
_SRC: ChexpertSource | None = None


def _init(src: ChexpertSource) -> None:
    global _SRC
    _SRC = src


def _decode(path: str) -> tuple[np.ndarray, ...]:
    img = Image.open(io.BytesIO(_SRC.read_bytes(path))).convert("L")
    return tuple(np.asarray(img.resize((s, s), Image.Resampling.LANCZOS), dtype=np.uint8) for s in SIZES)


def manifest_sha(manifest: pd.DataFrame) -> str:
    return hashlib.sha256(manifest[["Path", "split"]].to_csv(index=False).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="Kaggle zip or extracted CheXpert-v1.0-small folder")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    manifest = pd.read_parquet(PATHS.interim / "subset_manifest.parquet")
    n = len(manifest)
    PATHS.processed.mkdir(parents=True, exist_ok=True)
    arrays = {s: np.lib.format.open_memmap(PATHS.processed / f"images_{s}.npy", mode="w+",
                                           dtype=np.uint8, shape=(n, s, s)) for s in SIZES}

    src, t0 = ChexpertSource(args.source), time.time()
    with Pool(args.workers, initializer=_init, initargs=(src,)) as pool:
        for i, imgs in enumerate(pool.imap(_decode, manifest["Path"], chunksize=64)):
            for s, a in zip(SIZES, imgs):
                arrays[s][i] = a
            if (i + 1) % 2000 == 0 or i + 1 == n:
                print(f"{i + 1}/{n} images  ({time.time() - t0:.0f}s)", flush=True)
    for a in arrays.values():
        a.flush()

    meta = {"n": n, "sizes": list(SIZES), "manifest_sha256": manifest_sha(manifest),
            "resize": "full image -> square, PIL LANCZOS, grayscale uint8"}
    (PATHS.processed / "cache_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
