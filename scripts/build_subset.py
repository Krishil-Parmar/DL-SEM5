"""Phase 1: Day-1 data verification + the patient-level subset and splits (docs/04, docs/01 §3, decision D14).

    python scripts/build_subset.py --source ~/Downloads/archive.zip

- Verifies the CSV columns and counts (the docs/04 Day-1 checklist).
- Keeps frontal images only and groups them by patient.
- Shuffles patients with SUBSET_SEED and fills audit -> val_guarded -> val_open -> train to SPLIT_TARGETS
  (whole patients only, so no patient is ever in two splits).
- Adds the official CheXpert validation set (radiologist-labelled, disjoint patients) as `official_valid`,
  the clinical confirmation set; the official test images are not in the Kaggle mirror (D17).

Writes
  data/interim/subset_manifest.parquet   one row per image (paths and patient IDs stay in git-ignored data/)
  outputs/tables/data_verification.csv   Day-1 counts (aggregates only)
  outputs/tables/split_summary.csv       images / patients / studies / label prevalence per split
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chexpert_io import ChexpertSource, parse_patient_study  # noqa: E402
from src.config import PATHS, SPLIT_TARGETS, SUBSET_SEED  # noqa: E402
from src.labels import COMPETITION_TASKS, OBSERVATIONS  # noqa: E402

META_COLS = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA"]
FILL_ORDER = ["audit", "val_guarded", "val_open", "train"]  # held-out splits are filled first


def add_ids(df: pd.DataFrame) -> pd.DataFrame:
    ps = df["Path"].map(parse_patient_study)
    df = df.copy()
    df["patient"] = ps.str[0]
    df["study"] = ps.str[0] + "/" + ps.str[1]
    return df


def assign_splits(frontal: pd.DataFrame, seed: int) -> pd.Series:
    """Patient -> split. Whole patients only; a split is closed as soon as it reaches its target."""
    per_patient = frontal.groupby("patient").size()
    patients = np.array(sorted(per_patient.index))
    np.random.default_rng(seed).shuffle(patients)
    assignment, filled, k = {}, {s: 0 for s in FILL_ORDER}, 0
    for p in patients:
        if k == len(FILL_ORDER):
            break
        split = FILL_ORDER[k]
        assignment[p] = split
        filled[split] += int(per_patient[p])
        if filled[split] >= SPLIT_TARGETS[split]:
            k += 1
    return frontal["patient"].map(assignment)  # NaN = patient not used


def split_summary(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, g in m.groupby("split", sort=False):
        row = {"split": split, "images": len(g), "patients": g["patient"].nunique(),
               "studies": g["study"].nunique(), "age_mean": round(g["Age"].mean(), 1),
               "female_frac": round((g["Sex"] == "Female").mean(), 3),
               "ap_frac": round((g["AP/PA"] == "AP").mean(), 3)}
        for t in COMPETITION_TASKS:
            row[f"{t}_pos"] = round((g[t] == 1).mean(), 4)
            row[f"{t}_uncertain"] = round((g[t] == -1).mean(), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="Kaggle zip or extracted CheXpert-v1.0-small folder")
    ap.add_argument("--seed", type=int, default=SUBSET_SEED)
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = ap.parse_args()

    out = PATHS.interim / "subset_manifest.parquet"
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; the subset is frozen. Pass --force only if docs/07 is not frozen yet.")

    src = ChexpertSource(args.source)
    train, valid = add_ids(src.read_csv("train.csv")), add_ids(src.read_csv("valid.csv"))

    # --- Day-1 verification (docs/04) ---
    for name, df in (("train.csv", train), ("valid.csv", valid)):
        missing = [c for c in META_COLS + OBSERVATIONS if c not in df.columns]
        if missing:
            sys.exit(f"{name} is missing columns {missing}")
        bad = ~df[OBSERVATIONS].isin([1.0, 0.0, -1.0]) & df[OBSERVATIONS].notna()
        if bad.to_numpy().any():
            sys.exit(f"{name} has unexpected label values")
    if set(train["patient"]) & set(valid["patient"]):
        sys.exit("official valid patients overlap train patients - stop and ask (AGENTS.md §6)")
    if train["Path"].duplicated().any():
        sys.exit("duplicate Path rows in train.csv")

    frontal = train[train["Frontal/Lateral"] == "Frontal"].copy()
    vfrontal = valid[valid["Frontal/Lateral"] == "Frontal"].copy()
    verification = {
        "train_rows": len(train), "train_frontal": len(frontal),
        "train_lateral": int((train["Frontal/Lateral"] == "Lateral").sum()),
        "train_patients": train["patient"].nunique(), "train_studies": train["study"].nunique(),
        "train_frontal_patients": frontal["patient"].nunique(),
        "valid_rows": len(valid), "valid_frontal": len(vfrontal),
        "valid_patients": valid["patient"].nunique(), "valid_studies": valid["study"].nunique(),
        "valid_train_patient_overlap": 0,
    }

    # --- Patient-level subset ---
    frontal["split"] = assign_splits(frontal, args.seed)
    subset = frontal[frontal["split"].notna()]
    vfrontal["split"] = "official_valid"
    manifest = pd.concat([subset, vfrontal], ignore_index=True)
    manifest = manifest[["Path", "patient", "study", "split", "Sex", "Age", "Frontal/Lateral", "AP/PA",
                         *OBSERVATIONS]]
    order = {s: i for i, s in enumerate([*FILL_ORDER[::-1], "official_valid"])}  # train, val_open, ...
    manifest = (manifest.assign(_o=manifest["split"].map(order))
                .sort_values(["_o", "Path"]).drop(columns="_o").reset_index(drop=True))

    # Leakage guard: every patient belongs to exactly one split.
    if (manifest.groupby("patient")["split"].nunique() > 1).any():
        sys.exit("a patient landed in two splits - bug")

    digest = hashlib.sha256(manifest[["Path", "split"]].to_csv(index=False).encode()).hexdigest()
    verification["subset_images"] = len(subset)
    verification["manifest_sha256"] = digest

    PATHS.interim.mkdir(parents=True, exist_ok=True)
    PATHS.tables.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out, index=False)
    pd.Series(verification).rename("value").rename_axis("key").to_csv(PATHS.tables / "data_verification.csv")
    summary = split_summary(manifest)
    summary.to_csv(PATHS.tables / "split_summary.csv", index=False)

    print(pd.Series(verification).to_string())
    print()
    print(summary[["split", "images", "patients", "studies", "age_mean", "female_frac", "ap_frac"]].to_string(index=False))
    print(f"\nmanifest -> {out}\nsha256   {digest}  (record in docs/07 at freeze)")


if __name__ == "__main__":
    main()
