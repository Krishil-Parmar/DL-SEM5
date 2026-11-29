# 02 — Decision log

This log is append-only. Each entry records what was decided, why, and what would reopen it. To reverse a decision, add a new entry that supersedes it; don't delete history.

Format: `D<n> · date · status (Accepted / Pending / Superseded by Dx)`.

---

## Current decisions (read these)

### D24 · 2026-11-29 · Accepted — The official LLM runs use the Anthropic API, run by Aarav (docs/07 amendment 2)
- Aarav has Claude API access and the Colab Pro and Drive setup.
- The model stays the same: Claude Sonnet 4.6, now as `claude-sonnet-4-6` with `LLM_PROVIDER=anthropic`, which the frozen code already supports.
- One provider for all official LLM runs; mixing is not allowed.
- The handover is in `HANDOVER.md`.

### D23 · 2026-11-29 · Accepted — Test two more AI-in-training ideas as exploratory arms (docs/07 amendment 1)
The team asked to test the two most promising "AI helps training" ideas from the research (docs/03 §1–2). Both were pre-registered as an amendment before any audit number existed.
- **A5 hybrid (LLM warm start + TPE).** The best-evidenced idea: hybrids beat pure LLM tuners in a 300-trial study. The design is a clean ablation of C2: the only change is that TPE's 3 random startup trials become LLM picks.
- **A3 in-run coach.** Untested head to head in the literature. Sonnet adjusts LR, weight decay, dropout or augmentation, or stops or rolls back, after epochs 2 and 4, with no extra epochs. It is compared with A2, so only the coaching differs.

Safeguards:
- The headline is still the primary A2 vs C2 test.
- The new arms are Holm-corrected with the other secondary tests.
- A2 keeps running on the frozen commit.
- The coach hook is inert for every other arm, verified bit-identical.

### D20 · 2026-11-29 · Accepted — LLM arm runs Claude Sonnet 4.6 on Amazon Bedrock (AWS profile VELM)
The teammate who owns the LLM arm asked for **Amazon Bedrock** and a **Claude 4-series** model. Checked on 2026-11-29 with read-only calls:
- **`unibucks` profile:** every Bedrock inference quota is 0 in ap-southeast-2 and us-east-1. That covers Claude Opus 4.8, 4.7 and Sonnet 4.6, and even Amazon Nova Micro, so all calls fail with "Operation not allowed".
- **`VELM` profile:** only **Claude Sonnet 4.6** has quota: 6M tokens/min and 50 requests/min through the `au.` and `global.` profiles. Opus 4.8 and 4.7 have 0.
- **Decision:** model `au.anthropic.claude-sonnet-4-6`, the AU geo inference profile, so requests are processed in Australia. Client: `anthropic.AnthropicBedrock` in ap-southeast-2. The Mantle client rejected `au.*` IDs with a 404.

This supersedes "Claude Opus 5.5" in D5, D11 and D13. The arm ID changed from `A2_opus_tuner` to **`A2_llm_tuner`**. All of this happened **before the freeze**; no official LLM run had been made.

**For the reflection slide:** the tuner is a mid-tier model, not a frontier one. A null result says "Sonnet 4.6 at medium effort didn't beat TPE", not that "LLMs can't".

### D21 · 2026-11-29 · Accepted — AI budget lowered to US$15 (hard cap)
The team lowered the cap from US$30 (D14) to **US$15** (`src/config.API_BUDGET_USD`).
- **Enforcement:** every call goes through `src/budget.CostTracker`. Each process writes its own CSV in `outputs/logs/api_costs/`, and every check re-sums all of them, so parallel Colab runs share one cap.
- **Expected spend:** about $2–4 for 66 official calls, from a measured $0.016 for the first call.
- **Bedrock price:** assumed to be $3.30/$16.50 per MTok (first-party price + 10%). Verify against the AWS bill.

### D22 · 2026-11-29 · Accepted — A2 protocol details (frozen in docs/07)
- **Settings:**
  - adaptive thinking, effort `medium`, `max_tokens` 6000;
  - structured JSON output;
  - the system prompt `prompts/tuner_system_v1.md` is cached and contains no results from C1, C2 or the pilot.
- **Privacy:** what the LLM sees is a whitelist (`history_for_llm`) of each trial's config, per-epoch curve and final metrics. It never sees data, paths, seeds or anything from the audit or official sets.
- **Resume:** each proposal is persisted before its trial trains and replayed on resume, checked by a history digest. The API is never re-called for a persisted trial.
- **Failures:**
  - refusal, `max_tokens` or invalid JSON → one retry, then the incumbent config (logged);
  - transport error or budget exceeded → the run stops and is resumed later.
- **Hardware:** official runs use an **NVIDIA L4** on Colab, the same as C1 and C2, without deterministic mode, so the GPU noise floor is the same for every arm. Code is a pinned git checkout of the frozen commit, and results go to the shared Drive `outputs/`.
- **Pilot:** tag `pilot_a2`, 4 trials, on the M3 Mac. Never reported.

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

### D14 · 2026-11-28 · Accepted (budget part superseded by D21: US$15) — Patient-level subset of about 32k images; AI spend capped at US$30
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
