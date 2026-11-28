# 02 — Decision log

This log is append-only. Each entry records what was decided, why, and what would reopen it. To reverse a decision, add a new entry that supersedes it; don't delete history.

Format: `D<n> · date · status (Accepted / Pending / Superseded by Dx)`.

---

## Current decisions (read these)

### D11 · 2026-11-28 · Accepted — The LLM's job is to TUNE the CNN, not to label data
The project lead's intent: a conventional DL project in which an LLM replaces the conventional hyperparameter tuner (random search or Bayesian optimisation). The LLM reads the training curves and decides what to try next. The aim is a more accurate CNN, with everything else held the same, **without overfitting**.

This supersedes the earlier LLM-labels-reports design (D3, D5, D6, D9). The LLM sees **only metrics and hyperparameters**, never images or reports, so the dataset's terms are respected by design.

### D12 · 2026-11-28 · Accepted — Dataset: CheXpert (images plus rule-labeller labels only)
CheXpert stays the dataset (impactful, large, well known, and a radiologist-labelled test set exists). CheXpert Plus reports are **no longer needed**.

Alternatives considered earlier were radar (RAD-DAR, RadioML), wildlife and other chest X-ray sets. See docs/03, Appendix A.

### D13 · 2026-11-28 · Accepted — Fair-comparison protocol (after the Codex review)
- The architecture, batch size, optimiser, schedule and epochs per trial are **fixed** (`src/search_space.FIXED_TRAINING`). Only 6 training hyperparameters are tuned (`SEARCH_SPACE`).
- Every arm gets 12 trials × 6 epochs, no pruning, the same default as trial 1, and paired seeds.
- Bayesian optimisation is TPE with `n_startup_trials=4`. The default of 10 would make it near-random within 12 trials, which would unfairly weaken the baseline.
- **One predeclared primary comparison: A2 (Opus tuner) vs C2 (TPE).** It uses 6 paired runs, the audit split and a Wilcoxon test. Everything else is exploratory and Holm-corrected.
- Selected configs are retrained with 2 fresh seeds.

**Why:** a fair, single-variable comparison is the only way to say "better, with other parameters kept the same."

### D14 · 2026-11-28 · Accepted — Patient-level subset of about 32k images; AI spend capped at US$30
- The project lead set a **hard US$30 AI budget** and allowed subsetting. The subset size is driven by GPU time, since many trials are needed.
- Splits:
  - `train` ≈ 22k
  - `val_open` ≈ 2.5k
  - `val_guarded` ≈ 2.5k
  - `audit` ≈ 5k (never seen by any tuner)
  - plus the official 668-image radiologist test set
- That still meets rule 2 (≥10k). The cap is enforced in code by `src/budget.CostTracker`.

This supersedes D8 (whole dataset).

### D15 · 2026-11-28 · Accepted — Overfitting is measured, not assumed away
- **Audit split.** An untouched audit split gives the primary outcome. Each arm also gets an **optimism gap**: the validation AUROC the tuner believed, minus the audit AUROC.
- **Audit firewall.** Audit numbers stay sealed until the protocol is frozen in docs/07 and every core run is complete.
- **Thresholdout (Dwork et al. 2015).** It is tested only as an exploratory guard (A4), queried with a bounded per-patient loss and not AUROC. We don't claim its theoretical guarantee.
- **Prior-only control (A0).** This exploratory arm separates "reads curves" from "knows CheXpert folklore".

### D16 · 2026-11-28 · Accepted — The presentation story follows the project lead's framing, filled only from results
The story is: "conventional DL project → LLMs are cheap now → we used an LLM instead of conventional tuning → better by X with everything else the same → conventional practices may need revisiting." docs/06 has the script.

**Blanks are filled only from `outputs/tables/headline.csv`.** Pre-written honest wording covers better, similar and worse results.

### D17 · 2026-11-28 · Accepted — Data source: Kaggle mirror of CheXpert-v1.0-small
The Stanford AIMI page now offers only the full-resolution `CheXpert-v1.0.zip` (471 GB), plus `README.md`, `train_cheXbert.csv` and `train_visualCheXbert.csv`. It has no small version. We therefore use the Kaggle mirror `ashery/chexpert`: the same CheXpert-v1.0-small (~11 GB), with the same file layout, `train.csv` and `valid.csv`.

Caveat: Kaggle labels the mirror "CC0", but the uploader can't relicense Stanford's data, and the Stanford Research Use Agreement still applies. Conditions:
- the project lead is registered on AIMI;
- we never redistribute images or labels;
- we cite Irvin et al. 2019.

The project lead approved this. The official test images aren't in the mirror (see D18).

### D18 · 2026-11-28 · Accepted — Compute: Colab Pro (A100) for training; M3 Mac for data prep
- The project lead has Colab Pro with A100 GPUs, which replaces the Kaggle/Colab free-tier plan.
- CPU-bound work runs on the local Mac (Apple M3, 16 GB): building the subset, image caches, duplicate check and EDA.
- GPU work runs on Colab and reads the memmaps from Drive.
- Presentation date: **2026-11-30**. The project lead is doing the work alone, so scope will be cut to fit (see STATUS).

### D19 · 2026-11-28 · Pending (proposed by the agent; the team to confirm) — Scope for a 2-day deadline
**Kept:**
- E1 (MLP vs CNN);
- the core comparison C1 random vs C2 TPE vs A2 Opus, with 6 paired runs each on the A100;
- the audit firewall and pre-registration (docs/07 frozen before any audit number is seen).

**Clinical confirmation set:** the official test images aren't in the Kaggle mirror (D17). The **official CheXpert validation set** replaces them: 202 frontal images from 200 patients, with radiologist-consensus labels and patients disjoint from train. It is a split in the manifest (`official_valid`) and its predictions are sealed like the audit split's.

**Cut to future work:**
- exploratory arms A0, A1, A3, A4;
- the pretrained DenseNet-121 reference (M3);
- fresh-seed retrains of the selected configs.

**Pilots and roles:**
- The Apple-M3 pilot runs (tag `pilot_m3`) only check that the pipeline works. All reported numbers come from the A100.
- The LLM arm (A2) is run by a teammate. The project lead's part stops before the Claude API step.

**Reopen if:** the team wants any cut item and the time allows it. Each one is additive and needs no protocol change, except that adding arms after the freeze needs a docs/07 amendment.

### D7 · 2026-11-28 · Accepted — Model design progression: Dense → CNN (→ DenseNet-121 reference)
This covers the course content and gives criterion 2 a design story. E1 picks the architecture that E2 then tunes.

### D1 · 2026-11-28 · Accepted — Reject the Kaggle brain-MRI dataset
`simongraves/brain-mri-dataset` is a one-patient vendor sample from Unidata: 350 DICOM slices, a catalogue CSV and an example report. It fails rule 2. It is archived in `data/archive/`, which is git-ignored and safe to delete.

### D2 · 2026-11-28 · Accepted — Impactful domain only
The team rejected generic benchmarks such as Food-101 and CIFAR. The topic must be high-impact, such as medical imaging or radar.

### D10 · 2026-11-28 · Accepted — Codex (GPT-6 Astra) is used for critique only
A second-opinion model reviewed both designs. Its review of the tuner design led directly to D13–D15. Its output is critique, not a source of facts.

---

## Superseded (kept for history)

- **D3** (AI reads report text to make labels): superseded by D11.
- **D4** (CheXpert *plus CheXpert Plus reports*): superseded by D12. Reports are not needed.
- **D5** (Haiku labels reports, Opus adjudicates): superseded by D11.
- **D6** (evaluate only on radiologist labels): superseded by D13 and D15. The primary outcome is now the audit split; radiologist labels are the confirmation.
- **D8** (use the whole CheXpert dataset): superseded by D14 (subset to fit the GPU budget and the $30 AI cap).
- **D9** (permission needed to send reports to an API): no longer applicable. No data is sent to any API; only metrics are. If that ever changes, the concern returns.
