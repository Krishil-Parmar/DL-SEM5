# Brief for the slide deck: DL-SEM5 (CNN on CheXpert, tuned by an LLM)

## What this is
- A university Deep Learning group project, presented in **15 minutes** (about 12.5 minutes of talking).
- The slides must be **based on the Jupyter notebook**, and every number below comes from it. **Don't invent, round differently or add numbers.**
- Marking criteria:
  1. problem, data and EDA;
  2. model design, experiments and evaluation;
  3. presentation and critical reflection.

## Files to read (paths from the repo folder `DL-SEM5/`)
Read **only** these, in this order:
1. **This brief.** It is the single source of numbers and wording.
2. `docs/06_PRESENTATION_PLAN.md`: the original slide plan, story and reflection points. If it conflicts with this brief, **the brief wins**: docs/06 was written before the results and mentions "Opus" in places.
3. `outputs/tables/headline.csv`, `e2_arms.csv`, `e2_tests.csv`, `e1_models.csv`, `split_summary.csv`: only to cross-check numbers. They're already in this brief.
4. `outputs/figures/*.png`: the slide images, mapped to slides in the "Figures to use" table below.

**Don't open:**
- `.env` (an API key);
- `data/` (CheXpert images; licence and privacy);
- `outputs/tuning/**/sealed/`;
- `venv/`;
- `notebooks/main.ipynb`. Its outputs embed X-rays, and everything needed from it is in this brief.

`eda_examples.png` (real X-rays): leave a placeholder; Aarav inserts it himself.

## The story, in one line
A normal CNN detects 5 findings on chest X-rays. Instead of a conventional hyperparameter tuner, we let an LLM (**Claude Sonnet 4.6, via the Anthropic API**) read the training curves and choose the next settings. Everything else stayed identical.
**Result: the LLM was slightly ahead but did not clearly beat Bayesian optimisation.**

## Wording rules (non-negotiable)
- The model is **Claude Sonnet 4.6**. **Never write "Opus".**
- Never use "proves", "many-fold", "significantly better" or "LLM wins".
- Approved headline: **"The LLM tuner was slightly ahead in 5 of 6 runs, but did not clearly beat Bayesian optimisation."**
- Always add the scope line: **"One dataset, 12-trial budget, CNN trained from scratch."**
- The main comparison is **A2 (LLM) vs C2 (Bayesian optimisation / TPE)**. A5 and A3 are **exploratory** and must be labelled that way.

## Key numbers (all from the notebook)

### Data (slide 4)
- **CheXpert** subset of about 32,000 frontal and lateral chest X-rays at 128×128 px grayscale (16,384 pixel features).
- 5 findings: Atelectasis, Cardiomegaly, Consolidation, Edema and Pleural Effusion. Multi-label.
- **Splits by patient** (no patient in two splits):

| Split | Images | Patients | Used for |
|---|---|---|---|
| Train | 22,000 | 7,398 | trains the CNN |
| Validation (open) | 2,502 | 887 | tuners see this |
| Validation (guarded) | 2,500 | 771 | tuners see this |
| **Audit** | **5,001** | **1,708** | **sealed: no tuner or person saw it until all runs were done** |
| Official valid | 202 | 200 | radiologist labels, confirmation only |

- Average age about 61; 41% female; 84% AP view.
- Train positive rates:
  - Pleural Effusion 41%
  - Edema 25%
  - Atelectasis 15%
  - Cardiomegaly 12%
  - Consolidation 7%
- Up to 16% of labels are "uncertain" (Atelectasis).

### Model design, E1 (slide 6)
- Dense MLP (64 px, 2.2 M params): **0.695** validation AUROC.
- **4-block CNN** (128 px, 1.17 M params): **0.749** validation AUROC. **The CNN is chosen.**

### The fair fight (slide 7)
**Same for every tuner:**
- data, CNN and search space;
- **12 trials × 6 epochs** per run, **6 paired runs**, same seeds;
- the same default config as trial 1;
- same GPU (NVIDIA L4).

**Tuned (6 knobs):**
- learning rate 1e-4 to 0.03
- weight decay 1e-6 to 1e-2
- dropout 0 to 0.5
- label smoothing 0 to 0.2
- augmentation strength 0 to 1
- uncertain-label policy (zeros / ones / ignore)

**The contestants:**
- C1 = random search;
- C2 = Bayesian optimisation (Optuna TPE);
- **A2 = LLM tuner**.

**Exploratory:**
- A5 = LLM picks the first trials, then TPE;
- A3 = LLM tuner plus an "in-training coach".

**Protocol:**
- It was **pre-registered and frozen** before any audit result.
- The audit predictions were **unsealed once**, on 2026-11-30.

### How the LLM tuner works (slide 8)
Before each trial, the LLM gets only the hyperparameters and training curves. It sees **no images and no patient data**. It returns new settings plus a diagnosis and a rationale.

Real quote from the run-0 diary, before trial 2:
> **Diagnosis:** "Trial 1 shows mild underfitting (AUROC still rising at epoch 6, small gap). Atelectasis and Consolidation underperform. Model converges slowly at lr=0.001."
> **Rationale:** "Higher LR accelerates learning in 6 epochs. Ignoring uncertain labels removes noisy supervision."

Result: trial 2 scored 0.7524, beating the default's 0.7503.

### Headline result (slide 9): audit AUROC on unseen patients, mean of 6 runs

| Tuner | Audit AUROC |
|---|---|
| **A2: LLM tuner** | **0.7632** |
| C1: random search | 0.7624 |
| C2: Bayesian optimisation | 0.7616 |
| A3: LLM + coach (exploratory) | 0.7633 |
| A5: LLM → TPE hybrid (exploratory) | 0.7621 |

**Primary test, A2 − C2:**
- difference **+0.0016**;
- 95% CI **+0.0005 to +0.0024**;
- the LLM was ahead in **5 of 6** paired runs;
- exact Wilcoxon **p = 0.0625**. The pre-registered rule needs p < 0.05 to say "better", so the wording is "did not clearly beat".

Per-run differences: +0.0014, +0.0017, +0.0026, +0.0025, −0.0009, +0.0022.

**Secondary tests (Holm-corrected, exploratory):**
- vs random search: +0.0008 (p = 1.0);
- radiologist set (202 images): LLM 0.842 vs BO 0.834 (+0.0075, p_holm = 0.31).

### Overfitting check (slide 11)
- The **optimism gap** is validation AUROC minus audit AUROC for the selected model:
  - LLM −0.0106
  - BO −0.0101
  - random −0.0114
- Every tuner scored about 0.01 *higher* on unseen patients, so **none over-fitted the validation set**.

### Cost (slide 12)
- **Total API spend: $2.78 of a $15 cap.** The core LLM tuner (A2, 6 runs × 11 calls) made **66 calls for $1.06**, about **$0.18 per tuning run** and **$0.016 per call**. The exploratory arms cost $1.37 (A3 coach, 210 calls) and $0.20 (A5 hybrid, 18 calls); the rest went on smoke tests and the pilot.
- GPU time per arm, for 6 runs, is about the same (3.5–4.0 L4-hours).

### Exploratory arms (slide 12b)
- A5 hybrid vs C2: +0.0005 (Holm p = 1.0).
- A3 coach vs A2: +0.0001 (Holm p = 1.0).
- The coach made 144 decisions and changed something only 3 times. Example: "Val loss spiked at epoch 4 suggesting overfitting; rollback and regularize."
- Neither added anything.

### Critical reflection (slide 13)
1. The gap (+0.0016) is about the same as the measured **GPU run-to-run noise (0.001–0.002 AUROC)**.
2. **Random search did almost as well**. 12 trials of tuning barely moves a small CNN.
3. With n = 6 runs, the smallest possible p is 0.031, so the study has low statistical power.
4. Scope: one dataset, 128 px, 12-trial budget. Bayesian optimisation is known to catch up at larger budgets.
5. Sonnet 4.6 is a mid-tier model; Opus wasn't available on the team's accounts.
6. Audit labels come from an automatic labeller; the radiologist set is small.
7. **Privacy by design:** the LLM saw only numbers, never patient data.
8. Strength: the protocol was **pre-registered and the test patients sealed** until all runs finished, so there was no cherry-picking.

### Conclusion (slide 14), the sentence from notebook §12
> "Because LLMs are now cheap (total AI spend $2.78 of a $15 cap), we replaced conventional hyperparameter tuning with Claude Sonnet 4.6 reading the training curves. With everything else kept the same, the LLM was slightly ahead but did not clearly beat Bayesian optimisation on unseen patients (0.7632 vs 0.7616 mean AUROC; difference +0.0016, 95% CI +0.0005 to +0.0024; LLM ahead in 5 of 6 paired runs, Wilcoxon p = 0.062). Neither tuner over-fitted the validation set. Scope: one dataset, 12-trial budget, CNN from scratch."

## Figures to use (attach these PNGs; they're in the repo under `outputs/figures/`)

| Slide | File | Shows |
|---|---|---|
| 4 | `eda_split_design.png` | patient-level splits and the audit split |
| 5 | `eda_task_prevalence_by_split.png`, `eda_uncertainty.png`, `eda_demographics.png` | EDA. **Leave an empty placeholder box labelled "Example X-rays" for `eda_examples.png`; Aarav inserts it himself. Do not open that file** |
| 6 | `e1_learning_curves.png` | MLP vs CNN |
| 9 | `e2_audit_auroc.png` | headline: audit AUROC per arm |
| 10 | `e2_anytime.png` | best-so-far vs trials |
| 10 (alt) | `e2_val_progress.png` | validation progress per arm |
| 11 | `e2_optimism.png` | optimism gaps |

Keep arm colours consistent with the figures:
- C1 random = blue `#0072B2`
- C2 TPE = orange `#D55E00`
- A2 LLM = green `#009E73`
- A5 = pink `#CC79A7`
- A3 = yellow `#E69F00`

## Slide order (14 + 12b + backup)
1. Title + one-line story
2. Problem
3. The twist (cheap LLMs) + hypotheses
4. Dataset + splits
5. EDA
6. Model design (E1)
7. Fair fight
8. How the LLM tunes (quote)
9. **Headline result**
10. Anytime curves
11. Overfitting check
12. Cost
12b. Exploratory arms
13. Critical reflection
14. Conclusion

Backup: per-task AUROC and the pre-registration.
