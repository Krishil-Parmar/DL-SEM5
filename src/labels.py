"""CheXpert label definitions and uncertainty policies.

Raw value convention (CheXpert CSVs): 1.0 = positive, 0.0 = negative, -1.0 = uncertain, NaN (blank) = not mentioned.
The uncertainty policy is itself a tunable hyperparameter (`uncertainty_policy` in src/search_space.py).

Run `python -m src.labels` for a self-test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The 14 CheXpert observations (Irvin et al., 2019), official column order.
OBSERVATIONS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

# The 5 competition tasks we train and evaluate on.
COMPETITION_TASKS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

POLICIES = ("zeros", "ones", "ignore")


def apply_uncertainty_policy(
    labels: pd.DataFrame, policy: str, tasks: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Raw CheXpert values -> binary training targets + loss mask.

    - not mentioned (NaN) -> 0, included in the loss
    - uncertain (-1): "zeros" -> 0, "ones" -> 1, "ignore" -> excluded from the loss (mask = 0)

    Returns (targets, mask), float32 arrays of shape [N, len(tasks)].
    Multiply the per-element BCE loss by `mask` before averaging.
    Evaluation labels (audit split) always use "zeros" so every arm is scored on identical targets.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    tasks = tasks or COMPETITION_TASKS
    missing = [t for t in tasks if t not in labels.columns]
    if missing:
        raise KeyError(f"label columns missing: {missing}")

    raw = labels[tasks].to_numpy(dtype="float32")
    unexpected = ~np.isin(raw, [1.0, 0.0, -1.0]) & ~np.isnan(raw)
    if unexpected.any():
        raise ValueError(f"unexpected label values: {np.unique(raw[unexpected])}")

    uncertain = raw == -1.0
    targets = np.nan_to_num(raw, nan=0.0)
    mask = np.ones_like(targets, dtype="float32")
    if policy == "zeros":
        targets[uncertain] = 0.0
    elif policy == "ones":
        targets[uncertain] = 1.0
    else:  # ignore
        targets[uncertain] = 0.0
        mask[uncertain] = 0.0
    return targets.astype("float32"), mask


def _self_test() -> None:
    df = pd.DataFrame({t: [1.0, 0.0, -1.0, np.nan] for t in COMPETITION_TASKS})
    t0, m0 = apply_uncertainty_policy(df, "zeros")
    t1, m1 = apply_uncertainty_policy(df, "ones")
    ti, mi = apply_uncertainty_policy(df, "ignore")
    assert t0[:, 0].tolist() == [1, 0, 0, 0] and m0.min() == 1
    assert t1[:, 0].tolist() == [1, 0, 1, 0] and m1.min() == 1
    assert ti[:, 0].tolist() == [1, 0, 0, 0] and mi[:, 0].tolist() == [1, 1, 0, 1]
    try:
        apply_uncertainty_policy(pd.DataFrame({t: [2.0] for t in COMPETITION_TASKS}), "zeros")
    except ValueError:
        pass
    else:
        raise AssertionError("bad values should raise")
    print("src.labels self-test passed")


if __name__ == "__main__":
    _self_test()
