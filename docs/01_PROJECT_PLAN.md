# 01 — Project plan

## 1. The idea in one paragraph

This is a **conventional deep learning project**: a CNN trained on CheXpert chest X-rays to detect 5 pathologies. Normally you tune a CNN's training hyperparameters with methods that have been standard for over a decade, namely random search and Bayesian optimisation (TPE). LLMs are now cheap; this whole study's AI spend is capped at **US$15**. So we **replace the conventional tuner with an LLM (Claude Sonnet 4.6 on Amazon Bedrock; D20) that reads the training curves and decides what to try next**. We keep *everything else identical*: data, model, search space, number of trials, epochs, seeds and starting point. Then we measure whether the CNN ends up more accurate on patients no tuner ever saw, **without overfitting the validation set**.

## 2. Hypotheses (predeclared; frozen in docs/07 before any audit result is seen)

- **H1 (primary).** Over 6 paired tuning runs, the config selected by the LLM tuner (A2) reaches a higher **audit mean AUROC** than the config selected by Bayesian optimisation (C2), at equal trials and equal compute.
- **H2 (overfitting).** A2's *optimism gap* is no larger than C2's. The optimism gap is the validation AUROC the tuner believed, minus the audit AUROC of the same checkpoint. Its gains must not come from fitting the validation set.
- **H3 (mechanism, exploratory).** A2 beats a prior-only control (A0) that proposes all its configs without seeing results. Any gain therefore comes from *reading the curves*, not just from knowing CheXpert folklore.
- **H4 (cost, exploratory).** *Cut for the deadline (D19).* Cheap vs frontier tiers were not compared.

**Realistic expectations.**
- Published evidence (docs/03 §1) is mixed. LLM tuners tend to win in the first 5–10 trials, and Bayesian optimisation catches up by about 12–40 trials. Our 12-trial budget is exactly where an LLM has a fair chance, but **a null or negative result is possible and still presentable**.
- Never claim "many-fold" gains. Never generalise beyond this budget-constrained setting.

## 3. Data (decision D14)

- **Source:** CheXpert-v1.0-small, frontal images, labels from the CheXpert rule-based labeller. Official AIMI download; see docs/04.
- **Patient-level subset** (`src/config.SPLIT_TARGETS`, seed `SUBSET_SEED`). This size is driven by GPU time per trial, not by API cost; the LLM only ever sees metrics.

| Split | ≈ Images | Who sees it |
|---|---|---|
| `train` | 22,000 | Training |
| `val_open` | 2,500 | Every tuner (pooled with `val_guarded`, except in arm A4) |
| `val_guarded` | 2,500 | Every tuner, pooled. A4 sees it only through Thresholdout |
| `audit` | 5,000 | **No tuner, ever.** It gives the primary outcome and the overfitting measurement |
| Official test (500 studies) | 668 | Clinical confirmation with 5-radiologist labels, evaluated at study level |

- **Total:** about 32k images, so ≥10k samples. Each image is 128×128 = 16,384 pixel features (≥10).
- **Labels:**
  - Tasks are the 5 CheXpert competition pathologies (`src/labels.COMPETITION_TASKS`).
  - The *training* uncertainty policy is a tuned hyperparameter.
  - **Evaluation labels are fixed:** uncertain → 0 on audit, and radiologist labels on test.
- **Patient leakage:** every split is disjoint by patient ID. Also check for duplicate images across splits (docs/04 checklist).

## 4. Experiments

### E1 — Conventional model design (course content; criterion 2)
Default hyperparameters, `train` → `val`:
- **M1:** Dense/MLP on 64×64 flattened pixels.
- **M2:** the CNN `cnn4` at 128 px.
- **M3 (optional reference):** ImageNet-pretrained DenseNet-121 at 224 px.

E1 justifies the architecture that E2 then tunes. After E1, the architecture is **fixed** (`src/search_space.FIXED_TRAINING`).

### E2 — Tuner comparison (the research question)

**What stays fixed for every arm and every run:**
- the data and splits;
- the architecture, batch size, optimiser, LR schedule and warmup;
- **12 trials × 6 epochs per tuning run**, with no pruning in any arm;
- the same `SEARCH_SPACE` of 6 hyperparameters;
- trial 1 = `DEFAULT_CONFIG`;
- paired seeds: run *i* of every arm uses seed *i*;
- the same GPU type, where possible.

**Selection rule (same for all arms):** each run selects the trial with the best mean AUROC *on the validation view that arm is allowed to see*.

| Arm | Tuner | Status |
|---|---|---|
| `C1_random` | Random search | **Core** |
| `C2_tpe` | Bayesian optimisation: Optuna TPE, `n_startup_trials=4`, multivariate | **Core**, the conventional baseline |
| `A2_llm_tuner` | Claude Sonnet 4.6 (Bedrock) reads the trial table and per-epoch curve summaries, then proposes the next config as JSON (docs/05) | **Core**, the LLM tuner |
| `A0_opus_prior_only` | The LLM proposes all 12 configs up front and sees no results | Exploratory, **cut (D19)** |
| `A1_haiku_tuner` | Haiku 5.5 with the A2 protocol | Exploratory, **cut (D19)** |
| `A3_llm_coach` | A2, plus bounded in-trial adjustments after epochs 2 and 4 (no extra epochs) | **Exploratory, active** (docs/07 amendment 1) |
| `A5_llm_tpe_hybrid` | C2 (TPE), but its startup trials 2–4 are proposed by the LLM | **Exploratory, active** (docs/07 amendment 1) |
| `A4_opus_thresholdout` | A2, but `val_guarded` is visible only through Thresholdout (`src/thresholdout.py`) | Exploratory, **cut (D19)** |

**Repeats:**
- Core arms get **6 paired runs**.
- Exploratory arms get 6 runs if compute and budget allow, otherwise 3, clearly labelled.
- After tuning, each run's selected config is **retrained with 2 fresh seeds**, so tuning skill can be separated from lucky initialisations.

## 5. Evaluation protocol

| Measure | Definition |
|---|---|
| **Primary** | Audit mean AUROC (5 tasks) of each run's selected checkpoint. The effect is the **paired difference A2 − C2** over 6 runs: report the mean, a bootstrap CI over runs, and a Wilcoxon signed-rank test with α = 0.05. This is the only confirmatory test. |
| Optimism gap (H2) | The validation AUROC the tuner believed, minus the audit AUROC of the same checkpoint, per run. Compare arms on this. |
| Config quality | Audit AUROC of the fresh-seed retrains (mean of 2) |
| Anytime curve | After each trial, the *validation-selected* incumbent so far, evaluated on audit retrospectively. Never pick the best audit point. |
| Evaluation noise | Patient-cluster bootstrap CI on audit AUROC. Report it separately from between-run variation. |
| Clinical confirmation | Study-level AUROC on the official radiologist test set for each core arm's best-run config. Also examine studies where the radiologist and rule-labeller labels disagree. |
| Train–val gap | The final train−val loss gap of selected checkpoints (model-level overfitting) |
| Cost | API $ per arm (`outputs/logs/api_costs.csv`), GPU-hours per arm, and $ per +0.01 AUROC |
| Multiple comparisons | Every non-primary comparison is labelled exploratory and Holm-corrected |

**Audit firewall.** Audit predictions may be computed but must stay **sealed** until docs/07 is frozen (signed and dated) and every core run is complete. Nobody, human or agent, changes prompts, arms, metrics or selection rules after seeing audit numbers.

## 6. Phases and gates

| Phase | Goal | Gate to move on |
|---|---|---|
| **0. Access** | Download CheXpert-v1.0-small, the test labels and test images; ask the instructor the open questions | docs/04 Day-1 checklist all verified |
| **1. Data + EDA** | Patient-level subset and splits, duplicate check, 64 and 128 px caches, notebook §1–4 | Notebook §1–4 runs end-to-end; figures saved |
| **2. Conventional DL (E1) + harness** | M1/M2 (and optionally M3); a training function that logs per-epoch telemetry; C1 and C2 tuners; **pilot to time one epoch** | Notebook §5 done. C1 and C2 each run once successfully. **The project is submittable as a conventional DL project at this point.** |
| **3. Freeze** | Write the A2 prompt and harness, pilot on 1 run with ≤ $1. Fill in docs/07 and **freeze it** | docs/07 signed and dated |
| **4. Core runs** | 6 paired runs each of C1, C2 and A2, plus fresh-seed retrains | All 18 runs logged |
| **5. Exploratory** | A0 → A1 → A4 → A3, in that order, while budget and GPU allow | Whatever fits; label it clearly |
| **6. Unseal + analyse** | Audit, test and cost analysis; tuning diary; notebook §6–11 | Headline table done |
| **7. Slides** | Deck built from the notebook (docs/06) | Rehearsed in ≤ 13 minutes |

## 7. Compute and API budget

**GPU** (estimate; replace it with the Phase 2 pilot measurement):
- Core work is 3 arms × 6 runs × 72 epochs, plus retrains: about 1,500 epochs. At about 30 s per epoch that is roughly 13 GPU-hours. Each exploratory arm adds about 4 GPU-hours.
- Spread the runs across team members' Kaggle (≈30 GPU-h/week each) and Colab accounts. If epochs take more than about 60 s, shrink `train` (keeping the total ≥ 10k) before cutting repeats.

**API: hard cap of US$15**, enforced by `src/budget.CostTracker`:

| Item | Estimate (Sonnet 4.6 on Bedrock AU, $3.30 / $16.50 per MTok) |
|---|---|
| A2 core: 6 runs x 11 calls, effort medium, max_tokens 6000 | ~$2-4 expected; worst case ~$8 |
| Smoke + pilot (4 trials) | <$0.25 |
| Reserve | the rest of the US$15 cap |

- Compact the history in prompts (docs/05) and cache the static system prompt.
- If the remaining budget can't cover an exploratory arm's worst case, skip that arm and say so in the reflection.

## 8. Fallbacks

| If… | Then… |
|---|---|
| No API key or no budget | Run E1 + C1/C2 as a conventional project. The LLM part becomes "proposed future work" with the frozen protocol shown |
| An epoch takes too long | Shrink the `train` split (total ≥ 10k) or drop the 64 px MLP. Never drop the audit split |
| Test images unavailable | Report the audit results only, and say so |
| The LLM returns invalid or out-of-range configs | `src/search_space.validate_config` fixes and logs them. Report the repair rate as a finding |
| The LLM is not better | Use the honest version of the narrative (docs/06 §2). It is still a strong talk |
