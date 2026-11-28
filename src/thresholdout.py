"""Thresholdout: a reusable-holdout guard against overfitting the validation set while tuning.

Based on Dwork, Feldman, Hardt, Pitassi, Reingold & Roth, "Generalization in Adaptive Data Analysis and
Holdout Reuse" (NeurIPS 2015, https://arxiv.org/abs/1506.02629) / "The reusable holdout" (Science 2015).

Our adaptation (arm A4, docs/01 §4): validation is split by patient into
  - val_open    : the tuner may see scores on it freely ("free" side; the paper uses the training set here)
  - val_guarded : scores are revealed ONLY through this mechanism.
If the two scores agree within a noisy threshold, the tuner just gets the val_open score (it learns nothing new
about val_guarded). If they disagree, it gets a *noisy* val_guarded score and one unit of budget is spent.
When the budget is gone, only val_open scores are returned.

EXPLORATORY ONLY (arm A4). Implementation rules (from the Codex review, docs/02 D15):
  - Query statistic: use a bounded, per-example average - the mean per-PATIENT masked BCE, clipped to [0, 1] -
    not AUROC (a pairwise statistic, outside the paper's statistical-query setting). Report AUROC separately on
    the audit split.
  - The free side being a second validation split (not training data) is acceptable: it only needs to be
    independent of val_guarded (different patients). Never show the tuner raw val_guarded curves.
  - One Thresholdout instance per tuning run; log every query; when the budget is exhausted only val_open
    scores are returned (already handled below).
  - Even so, the original guarantee is not claimed - we *measure* the effect (optimism gap on audit).

Calibrate `threshold` and `sigma` in Phase 2 from the conventional runs: look at the typical
|loss(val_open) - loss(val_guarded)| for the same model; the threshold should sit a bit above that.

Run `python -m src.thresholdout` for a self-test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Thresholdout:
    threshold: float = 0.02   # T: allowed |guarded - open| before revealing the guarded score (clipped-BCE units)
    sigma: float = 0.005      # Laplace noise scale
    budget: int = 10          # how many times the guarded score may be revealed
    seed: int = 0
    log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._t_hat = self.threshold + self._rng.laplace(0.0, 2 * self.sigma)

    def query(self, open_score: float, guarded_score: float) -> float:
        """Return the score the tuner is allowed to see for one trial."""
        revealed = False
        if self.budget >= 1:
            eta = self._rng.laplace(0.0, 4 * self.sigma)
            if abs(guarded_score - open_score) > self._t_hat + eta:
                out = guarded_score + self._rng.laplace(0.0, self.sigma)
                self.budget -= 1
                self._t_hat = self.threshold + self._rng.laplace(0.0, 2 * self.sigma)
                revealed = True
            else:
                out = open_score
        else:
            out = open_score
        self.log.append(
            {"open": open_score, "guarded": guarded_score, "returned": float(out),
             "revealed": revealed, "budget_left": self.budget}
        )
        return float(out)


def _self_test() -> None:
    t = Thresholdout(threshold=0.02, sigma=0.001, budget=2, seed=0)
    assert t.query(0.80, 0.805) == 0.80                      # agree -> free score, nothing leaked
    out = t.query(0.80, 0.70)                                 # disagree -> noisy guarded score
    assert abs(out - 0.70) < 0.02 and t.budget == 1
    t.query(0.90, 0.60)
    assert t.budget == 0
    assert t.query(0.85, 0.50) == 0.85                       # budget exhausted -> free score only
    assert len(t.log) == 4 and sum(r["revealed"] for r in t.log) == 2
    print("src.thresholdout self-test passed")


if __name__ == "__main__":
    _self_test()
