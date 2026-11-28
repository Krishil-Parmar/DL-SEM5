"""Phase 1: look for duplicate or near-duplicate images, above all ones that cross a split (docs/04 checklist).

    python scripts/check_duplicates.py

Two stages, because chest X-rays look alike at low resolution and perceptual hashes alone over-match:
  1. candidates: 64-bit perceptual hash (imagehash.phash) on the 128 px cache, Hamming distance <= --max-hamming
  2. confirmed:  mean absolute pixel difference on the 64 px cache <= --max-mad (grey levels, 0-255)

Writes
  data/interim/duplicate_pairs.csv        confirmed pairs (row indices, splits, patients); git-ignored
  outputs/tables/duplicate_summary.csv    counts only: within/cross patient, within/cross split
Cross-split confirmed pairs must be resolved (drop one side) before docs/07 is frozen.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PATHS  # noqa: E402


def phash64(images: np.ndarray) -> np.ndarray:
    out = np.empty(len(images), dtype=np.uint64)
    for i, a in enumerate(images):
        bits = imagehash.phash(Image.fromarray(a)).hash.flatten()
        out[i] = np.uint64(int("".join("1" if b else "0" for b in bits), 2))
    return out


def candidate_pairs(h: np.ndarray, max_d: int, chunk: int = 2048) -> list[tuple[int, int, int]]:
    pairs = []
    for start in range(0, len(h), chunk):
        block = h[start:start + chunk]
        d = np.bitwise_count(block[:, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= max_d)
        for i, j in zip(ii + start, jj):
            if i < j:
                pairs.append((int(i), int(j), int(d[i - start, j])))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--max-mad", type=float, default=4.0)
    args = ap.parse_args()

    manifest = pd.read_parquet(PATHS.interim / "subset_manifest.parquet")
    im128 = np.load(PATHS.processed / "images_128.npy", mmap_mode="r")
    im64 = np.load(PATHS.processed / "images_64.npy", mmap_mode="r")
    assert len(manifest) == len(im128), "cache does not match manifest - rerun cache_images.py"

    h = phash64(im128)
    cands = candidate_pairs(h, args.max_hamming)
    print(f"{len(cands)} candidate pairs at Hamming <= {args.max_hamming}")

    rows = []
    for i, j, d in cands:
        mad = float(np.abs(im64[i].astype(np.int16) - im64[j].astype(np.int16)).mean())
        if mad <= args.max_mad:
            rows.append({"i": i, "j": j, "hamming": d, "mad": round(mad, 2),
                         "split_i": manifest.at[i, "split"], "split_j": manifest.at[j, "split"],
                         "patient_i": manifest.at[i, "patient"], "patient_j": manifest.at[j, "patient"]})
    pairs = pd.DataFrame(rows, columns=["i", "j", "hamming", "mad", "split_i", "split_j", "patient_i", "patient_j"])
    pairs.to_csv(PATHS.interim / "duplicate_pairs.csv", index=False)

    same_patient = pairs["patient_i"] == pairs["patient_j"]
    cross_split = pairs["split_i"] != pairs["split_j"]
    summary = pd.Series({
        "images_checked": len(manifest), "candidate_pairs": len(cands), "confirmed_pairs": len(pairs),
        "confirmed_same_patient": int(same_patient.sum()),
        "confirmed_cross_patient_same_split": int((~same_patient & ~cross_split).sum()),
        "confirmed_cross_split": int(cross_split.sum()),
        "max_hamming": args.max_hamming, "max_mad": args.max_mad,
    }, name="value").rename_axis("key")
    summary.to_csv(PATHS.tables / "duplicate_summary.csv")
    print(summary.to_string())
    if cross_split.any():
        print("\nCROSS-SPLIT DUPLICATES FOUND - resolve before freezing docs/07:")
        print(pairs[cross_split].to_string(index=False))


if __name__ == "__main__":
    main()
