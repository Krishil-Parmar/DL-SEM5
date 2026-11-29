"""Single source of truth for paths and project constants.

Import from here instead of hard-coding:
    from src.config import PATHS, ARMS, SPLIT_TARGETS, EPOCH_BUDGET_PER_RUN, API_BUDGET_USD
Set the environment variable DL_GP_DATA_DIR to keep data outside the repo (e.g. Google Drive on Colab).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    data: Path
    outputs: Path

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def chexpert_small(self) -> Path:  # CheXpert-v1.0-small as downloaded
        return self.raw / "chexpert-small"

    @property
    def test(self) -> Path:  # official radiologist-labelled test images + groundtruth.csv
        return self.raw / "test"

    @property
    def interim(self) -> Path:
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def figures(self) -> Path:
        return self.outputs / "figures"

    @property
    def tables(self) -> Path:
        return self.outputs / "tables"

    @property
    def tuning(self) -> Path:  # per-run trial histories + LLM decisions/rationales (the "tuning diary")
        return self.outputs / "tuning"

    @property
    def checkpoints(self) -> Path:
        return self.outputs / "checkpoints"

    @property
    def logs(self) -> Path:
        return self.outputs / "logs"


PATHS = Paths(
    data=Path(os.environ.get("DL_GP_DATA_DIR") or REPO_ROOT / "data"),
    # DL_GP_OUTPUTS_DIR lets a git clone of a branch (e.g. on Colab) write into the shared outputs/ on Drive
    outputs=Path(os.environ.get("DL_GP_OUTPUTS_DIR") or REPO_ROOT / "outputs"),
)

# --- Data (decision D14): patient-level subset of CheXpert frontal images; >= 10k samples (course rule) ---
SPLIT_TARGETS = {          # approximate image counts; splits are made BY PATIENT so counts are not exact
    "train": 22_000,
    "val_open": 2_500,     # tuners see this freely
    "val_guarded": 2_500,  # A4 sees it only via Thresholdout; every other arm sees val_open + val_guarded pooled
    "audit": 5_000,        # NO tuner ever sees it -> primary outcome + overfitting (optimism) measurement
}
# plus the official CheXpert test set (500 studies, 5-radiologist labels) as clinical confirmation
IMAGE_SIZE = 128           # the tuned CNN trains from scratch at 128 px
SUBSET_SEED = 2026

# --- Tuning protocol (docs/01 §4; frozen in docs/07 before any audit result is seen) ---
TRIALS_PER_RUN = 12        # every arm gets exactly 12 trials x 6 epochs (src.search_space.FIXED_TRAINING) per run
REPEATS = 6                # paired tuning runs per CORE arm (seeds 0-5; run i of every arm shares seed i)
FRESH_SEED_RETRAINS = 2    # selected config of each run is retrained with 2 new seeds -> separates luck from tuning
BOOTSTRAP_RESAMPLES = 1000 # patient-cluster bootstrap on the audit split

PRIMARY_COMPARISON = ("A2_llm_tuner", "C2_tpe")   # the ONE predeclared confirmatory test (docs/07)

CORE_ARMS = {
    "C1_random": "Conventional: random search",
    "C2_tpe": "Conventional: Bayesian optimisation (Optuna TPE, n_startup_trials=4)",
    "A2_llm_tuner": "LLM: Claude Sonnet 4.6 (Amazon Bedrock) reads the trial history + training curves and "
                    "proposes the next config (D20; was 'A2_opus_tuner' before the freeze)",
}
EXPLORATORY_ARMS = {  # docs/07 amendment 1: run AFTER the core A2 runs, same protocol, labelled exploratory
    "A5_llm_tpe_hybrid": "Hybrid: C2 (TPE) but its startup trials 2-4 are chosen by the LLM; TPE does 5-12",
    "A3_llm_coach": "Coach: A2 + the LLM adjusts training inside each trial after epochs 2 and 4 (bounded actions)",
}
CUT_ARMS = {  # cut for the deadline (D19) - names kept for reference only, not implemented
    "A0_opus_prior_only": "Control: LLM proposes all 12 configs up front, seeing NO results",
    "A1_haiku_tuner": "Cheaper model tier with the A2 protocol",
    "A4_opus_thresholdout": "A2, but val_guarded only visible through Thresholdout",
}
ARMS = {**CORE_ARMS, **EXPLORATORY_ARMS}

# --- LLM API (decisions D11, D14, D20) ---
# The A2 model/provider live in src/llm_client.py (Bedrock `au.anthropic.claude-sonnet-4-6`, AWS profile VELM locally).
HAIKU_MODEL = "claude-haiku-5-5"   # (exploratory arms, cut) $0.10 / $0.50 per MTok
OPUS_MODEL = "claude-opus-5-5"     # (not available on the team's Bedrock accounts - D20)
API_BUDGET_USD = 15.0              # HARD cap for the whole project (lowered from US$30 by the team, 2026-11-29) - see src/budget.py
