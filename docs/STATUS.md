# STATUS — read me first, update me last

_Last updated: 2026-11-30 09:30: **all official runs done, audit unsealed once, notebook re-run**. Next: slides (docs/06)_

## Current phase: **Phase 4: results in, presentation. All 30 official runs complete on a Colab L4; audit unsealed 2026-11-30.**
Everything is on **`main`** (2026-11-30: `phase1-2-conventional` and `phase3-llm-tuner` were fast-forwarded into `main` and deleted). The pinned run commits `b569b77` and `af6a01c` are in `main`'s history.

### Phase 3 summary (LLM arm, teammate)
- **Model:** Claude **Sonnet 4.6** on **Amazon Bedrock** (`au.anthropic.claude-sonnet-4-6`, AWS profile **VELM**; D20). The `unibucks` account has 0 Bedrock quota, and VELM has quota only for Sonnet 4.6, so Opus wasn't possible.
- **Budget:** API cap **US$15** (D21). Spent in total: **$2.78** (all official LLM runs plus checks, smoke tests and pilot; 2026-11-30).
- **Code:** `src/tuners.LLMTuner` and `src/llm_client.py`; prompt `prompts/tuner_system_v1.md`. The mocked self-test (`python -m src.tuners`) passes. The real end-to-end smoke test passes, as do both credential paths (profile, and env keys with a session token).
- **Pilot** (`pilot_a2`, Apple M3, validation only, never reported): complete, 4 trials.
  - Scores: 0.7484 (default), then the LLM's picks 0.7504, 0.7486 and 0.7474. Selected: trial 2.
  - All 3 LLM calls parsed cleanly: no repairs, retries or fallbacks.
  - Sensible diagnoses, e.g. "AUROC still rising at epoch 6 … underfitting".
  - Total API spend so far: **$0.07**.
  - Trials 2–3 took 1.4–2.6 h because the Mac slept; the code was fine.
- **Freeze:** docs/07 was frozen at 2026-11-29 17:53, before any official A2 run and before any audit number existed.
- **Amendment 1 (D23)** adds two exploratory arms, queued after the 6 A2 runs:
  - `A5_llm_tpe_hybrid`: LLM picks trials 2–4, then TPE.
  - `A3_llm_coach`: A2 plus an in-run coach after epochs 2 and 4.
  - Code `af6a01c`. The no-coach path is bit-identical to the frozen code. Real smoke tests pass (coach and hybrid). Expected extra spend is about $3.
- **Evaluation:** `scripts/unseal_and_evaluate.py` is written and tested on synthetic data only. It refuses to run until docs/07 is frozen and all 18 core runs are complete.

## Done
- [x] Instructor brief, plan, LLM tuner spec, presentation plan and pre-registration template (docs/00–07)
- [x] Fairness, overfitting and budget code with self-tests (`src/search_space.py`, `src/thresholdout.py`, `src/budget.py`, `src/labels.py`, `src/config.py`)
- [x] **Data:** Kaggle mirror of CheXpert-v1.0-small (D17), at `data/raw/chexpert-small/CheXpert-v1.0-small_kaggle.zip`. Read straight from the zip by `src/chexpert_io.py`.
- [x] **Day-1 checks:** columns and label values valid; counts match the published dataset; official-valid patients are disjoint from train (`outputs/tables/data_verification.csv`)
- [x] **Patient-level subset** (`scripts/build_subset.py`, seed 2026):

  | Split | Images |
  |---|---|
  | train | 22,000 |
  | val_open | 2,502 |
  | val_guarded | 2,500 |
  | audit | 5,001 |
  | official_valid (radiologist set, replaces the test set: D19) | 202 |

  No patient is in two splits. Manifest sha256 `b6a8b08d…45ace4`; record it in docs/07 at the freeze.
- [x] **Image caches** at 128 and 64 px (`scripts/cache_images.py`), copied to Drive at `My Drive/DL-SEM5/data/`
- [x] **Duplicate check** (`scripts/check_duplicates.py`): 5 confirmed pairs, all within the same patient, none crossing a split. The closest pair from different patients differs by 12.4 grey levels (MAD), against ≤ 2 for the real duplicates.
- [x] **Notebook §0–4** (setup, problem, dataset, EDA, split design) runs top to bottom; figures in `outputs/figures/eda_*.png`
- [x] **Training harness:**
  - `src/data.py`: GPU-resident data, augmentation without flips, labels
  - `src/models.py`: `cnn4` and the MLP
  - `src/train.py`: per-epoch telemetry; audit and official_valid predictions are written **sealed** and never scored
  - `src/tuners.py`: C1 random search and C2 TPE (resumable, paired seeds), with a `Tuner` interface where A2 plugs in
  - `scripts/run_tuner.py`, `scripts/run_e1.py`, `scripts/time_epoch.py`
- [x] **Epoch timing, M3 (MPS):** 82.7 s train + 8.3 s eval per epoch (`outputs/tables/epoch_timing.csv`). The M3 is only the pilot device; the ~60 s gate applies to the A100.
- [x] **Git hygiene:** nbstripout strips notebook outputs on commit (they embed X-ray images). `eda_examples.png` and `eda_pixel_quality.png` are git-ignored for licence reasons, but stay on disk for the slides.

- [x] **Phase 2 gate met on the M3 pilot** (`outputs/logs/pilot_m3.log`, `outputs/tuning/pilot_m3/`, figure `e2_val_progress_pilot_m3.png`): each tuner ran 12 trials once, with no failures. Validation AUROC only; pilot numbers are **not** reported.

  | Arm (run 0) | Best val AUROC | Selected trial | Range over 12 trials | Wall time (M3) |
  |---|---|---|---|---|
  | C1 random | 0.7511 | 12 | 0.727–0.751 | 2.4 h |
  | C2 TPE | 0.7534 | 7 | 0.725–0.753 | 2.5 h |

  Trial 1 (DEFAULT_CONFIG, same seed) scored 0.7484 in **both** arms, so on the M3 the paired design reproduces exactly (not on CUDA; see below). A learning rate near 1e-3 is best; lr > 1e-2 costs about 0.015–0.02.
  **Heads-up for the analysis:** the whole search spans only about 0.03 AUROC, and best-of-12 differences between tuners are about 0.002. Expect arm differences to be small relative to run-to-run noise, so the paired 6-run design and the honest-wording plan (docs/06 §2) matter.
- [x] **Official conventional runs on Colab, NVIDIA L4** (A100 and G4 were unavailable; L4: 11.1 s train + 1.7 s eval per epoch). All 12 runs × 12 trials finished with no failures; about 40 min per run, 3 runs in parallel. `outputs/tables/tuning_val_summary.csv`, figure `e2_val_progress.png`. **Validation only; the audit split is still sealed.**
  - E1 (L4): **CNN 0.749 vs MLP 0.695** (`e1_models.csv`)
  - Best validation AUROC per run: **C1 random 0.7510 ± 0.0008**, **C2 TPE 0.7516 ± 0.0014** (mean ± SD over 6 runs). Paired C2−C1 differences per run: +0.0014, +0.0020, −0.0004, −0.0016, −0.0010, +0.0026.
  - In 5 of 12 runs, trial 1 (the default) was already the best. Tuning moves validation AUROC very little on this setup.
  - **GPU nondeterminism:** trial 1 has the same config and seed in both arms, but on CUDA the scores differ by up to 0.002 (SD about 0.0013) because of cuDNN autotune and bf16. On the M3 they matched exactly. This noise floor is about as large as the C1/C2 gap. Report it as a measured noise floor in the evaluation slide. A2 must use the **same settings on an L4**, with no deterministic mode, so it gets the same noise.
- [x] Colab launcher `scripts/colab_runner.ipynb` (ran end to end on a Colab L4, 2026-11-29) and notebook §4–6. Code and data are already pushed to Drive (`My Drive/DL-SEM5/repo`, `.../data`).
- E1 pilot (M3): **CNN 0.748 vs MLP 0.696** pooled-val mean AUROC after 6 epochs, which supports tuning the CNN. Superseded by the L4 run above.

## Next actions (in order)
| # | Who | Task |
|---|---|---|
| 1 | Aarav + agent | Build the slides from `notebooks/main.ipynb` (docs/06, including slide 12b). Change any "Opus" wording to **Claude Sonnet 4.6 via the Anthropic API**. Headline wording: "slightly ahead but did not clearly beat" (docs/07 rule: CI low > 0 but p = 0.0625 ≥ 0.05) |
| 2 | Krishil | Make the GitHub repo **private**: the notebook outputs on `main` include example X-rays (CheXpert licence) |

## Open questions
| Question | Answer |
|---|---|
| Submission / presentation deadline? | **2026-11-30** (presentation) |
| Team members & who owns what? | Groups of 3–4 (instructor rule). The project lead (Aarav) does Phases 0–2; a teammate does the LLM arm |
| Instructor: LLM-as-tuner OK? pretrained reference OK? pixels = features? Q&A inside 15 min? | Asked by the team and treated as resolved. Don't re-raise |
| Whose Anthropic account / key? | **Resolved (D20):** Amazon Bedrock with the teammate's AWS profile VELM (Sonnet 4.6). Cap US$15 |
| Whose GPUs run the GPU-hours? | Project lead's Colab Pro, per D18. The core runs used an **L4** because no A100 was free; A2 must use an L4 too |
| Data source | Kaggle mirror `ashery/chexpert` (D17). The AIMI page has only the 471 GB full-resolution zip |

## Blockers
- None. (Push access was granted on 2026-11-29 and the branch is pushed.)

## Log (newest first)
- **2026-11-30 (12:20)**: Merged everything into `main` as a fast-forward to `ff901a7`, then deleted `phase1-2-conventional` and `phase3-llm-tuner` locally and on GitHub. Lead's decision: the teammate agreed. Branch names in HANDOVER.md are historical.
- **2026-11-30 (12:00)**: Cloud code review (ultrareview) of the Phase 3 code. **No finding changes a reported number.**
  - **unseal_and_evaluate:** `select_trial` can return None, which would crash on a run with no finite score. Not triggered: all 360 official trials have finite scores, and the unseal already ran once.
  - **src/train.py (frozen):** a coach rollback aliases the optimiser snapshot, so a *second* rollback to the same epoch would restore stale Adam moments. Not triggered: A3 made only 2 rollbacks, in different trials (run3 trial4 and trial8).
  - **Budget:** the shared cap can race between the 3 parallel processes, and the Colab launcher copies cost logs only from the pinned commits. No effect at $2.78 of $15. It's the known $0.035 undercount in headline.csv.
  - **Fixed in the notebook:**
    - The §12 headline wording now follows the sign of the difference and the optimism-gap values, so it's no longer fixed text. The output is unchanged for our results.
    - §10 now shows cost per arm (A2 66 calls, $1.06).
  - **Not fixed:** refactor nits (three copies of the selection rule; duplicated coach and TPE helpers) live in frozen code or the one-shot script, so they were left alone and are a limitation only.
- **2026-11-30 (09:30)**: Official LLM runs complete, audit unsealed **once**, notebook re-run.
  - **Runs:** A2, A5 and A3 × 6 runs × 12/12 trials on a Colab L4 (Anthropic API, `claude-sonnet-4-6`). The queue started 2026-11-29 22:17 AEDT and finished about 02:21. All 30 runs (C1, C2, A2, A5, A3) are complete.
  - **Unseal:** launcher §8 at about 07:59 AEDT, by Aarav. docs/07 is ticked.
  - **Primary result (audit mean AUROC, 5,001 images):**
    - A2 **0.7632** vs C2 **0.7616**, C1 0.7624.
    - A2 − C2 = **+0.0016** (95% bootstrap CI +0.0005 to +0.0024; patient-bootstrap CI +0.0004 to +0.0028).
    - A2 ahead in 5/6 runs. Exact Wilcoxon **p = 0.0625**.
    - Under the docs/07 rule, the wording is "**did not clearly beat**", because p ≥ 0.05.
  - **Secondary (Holm):**
    - A2 − C1 is +0.0008 (p_holm 1.0).
    - Optimism gap: A2 −0.0106 vs C2 −0.0101. Audit is above validation for every arm, so there is no validation over-fitting (p_holm 1.0).
    - official_valid (202 images, radiologist labels): A2 0.842 vs C2 0.834 (p_holm 0.31).
  - **Exploratory:** A5 0.7621 (vs C2 +0.0005), A3 0.7633 (vs A2 +0.0001), both Holm p = 1.0.
  - **Caveat:** the A2 − C2 gap is the size of the measured CUDA noise floor (0.001–0.002).
  - **Cost:** **$2.78** of the $15 cap across all logs. Official runs: A2 66 calls ($1.06, about $0.18 per tuning run), A3 210 calls ($1.37), A5 18 calls ($0.20); the rest was smoke tests and the pilot. Every call used Claude Sonnet 4.6 (297 via the Anthropic API; 14 earlier pilot or smoke-test calls via Bedrock). `headline.csv` says $2.74, because Colab didn't have the local smoke-test and pilot logs (about $0.035). Notebook §10 and §12 use the full $2.78.
  - **Notebook:** runs top to bottom on the M3 (`dl-sem5-venv` kernel). The §12 headline now prints 4 decimal places, the win count and p, and the cost from all logs. "Amazon Bedrock" wording was changed to the Anthropic API (amendment 2).
- **2026-11-29 (21:35)**: Handover to Aarav, who has Claude API access.
  - Amendment 2 / D24: the official LLM runs use the Anthropic API (`claude-sonnet-4-6`, the same model as on Bedrock), with one provider for all runs.
  - The launcher got a provider switch (`LLM_PROVIDER`) with Colab Secrets or hidden-prompt keys.
  - Wrote `HANDOVER.md`.
  - A VELM EC2 L4 quota request (8 vCPU, on-demand and spot) was filed and is pending; it isn't needed if Colab works.
- **2026-11-29 (21:30)**: Official runs will go through the **VS Code Colab extension** (`google.colab` 0.9.7).
  - The team confirmed the **L4** GPU, as frozen.
  - Launcher change: the extension has no Colab Secrets, so AWS keys come from hidden `getpass` prompts (`USE_COLAB_SECRETS = False`).
  - Added a one-call Bedrock check before the queue starts.
  - The extension mounts Drive with the same `drive.mount('/content/drive')` call the launcher already uses.
- **2026-11-29 (21:15)**: **Amendment 1**: exploratory arms A5 (LLM warm start + TPE) and A3 (in-run coach), requested by the team.
  - Implemented with mocked tests.
  - Real smoke tests: the coach's schema is accepted, and the hybrid hands over to TPE at trial 5. The coach was conservative in the smoke runs (always "continue").
  - Proved the no-coach training path is bit-identical to the frozen commit.
  - The launcher runs A2 from `b569b77` and the new arms from `af6a01c`, with A2 queued first.
  - The notebook runs top to bottom after a fix to the duplicate-check cell, which now works without the private pairs file.
  - Spend so far: $0.14.
- **2026-11-29 (17:55)**: Phase 3 (LLM arm) by the teammate's agent.
  - **Access:** Bedrock is blocked on `unibucks` (every quota is 0, so calls fail with "Operation not allowed"). On VELM only Sonnet 4.6 has quota, so A2 = Sonnet 4.6 (D20). The cap was lowered to $15 (D21).
  - **Built and tested:** LLMTuner, the Bedrock client, the shared-cap CostTracker, the prompt, the mocked self-test, the evaluation script (synthetic self-test), Colab launcher sections for A2 and unsealing, and notebook §7–12 loaders.
  - **Smoke test:** 1 real call, $0.016. The Bedrock request is accepted with structured output, adaptive thinking and effort.
  - **Pilot:** complete (4 trials, 3 clean LLM calls; scores 0.7484 → 0.7504 / 0.7486 / 0.7474). Slowed by Mac sleep.
  - **Housekeeping:** moved the CheXpert caches out of an untracked `data copy/` folder (which git did not ignore) into `data/`. Installed the `nbstripout` filter as *required* in this clone; it was missing, so notebook outputs with X-ray images could otherwise have been committed.
  - **Freeze:** docs/07 frozen against `b569b77`.
  - **Blocker:** none from the agent side. The official runs need a human with Colab (L4) and access to the Drive folder.
- **2026-11-29 (12:00)** — Colab official runs done on an L4: E1, then C1 + C2 × 6 runs × 12 trials, 144 trials with no failures. Validation-only results above. Found that CUDA nondeterminism is about 0.001–0.002 AUROC. The Mac's Google Drive app had quit at 08:50; the agent restarted it, then pulled the results and re-executed the notebook with no errors.
- **2026-11-29 (04:50)** — M3 pilot finished: E1 (CNN 0.748 vs MLP 0.696), then C1 run 0 (best 0.7511) and C2 run 0 (best 0.7534), validation AUROC only. About 12 min per 6-epoch trial on the M3. Phase 2 gate met. Notebook re-executed with no errors; pilot outputs committed (sealed predictions are git-ignored and were not opened). The agent stopped here, before Colab and the Claude API step.
- **2026-11-28 (night)** — Phases 1–2 by the agent.
  - Subset built: 32,205 images, 0 cross-split duplicates.
  - Caches built and copied to Drive.
  - Notebook §0–4 written.
  - Harness and tuners written, then reviewed by the orchestrator. One fix: a diverged trial (NaN predictions) is scored as failed instead of crashing the run, and it can never be selected.
  - M3 epoch time: 83 s train + 8 s eval.
  - Overnight M3 pilot started.
  - Scope cut proposed for the 2-day deadline (D19, pending team confirmation).
  - Licence: X-ray images kept out of git.
- **2026-11-28 (evening)** — Phase 0 access work.
  - The AIMI CheXpert page has only the full-resolution `CheXpert-v1.0.zip` (471.12 GB) plus the cheXbert/visualCheXbert CSVs. CheXpert-v1.0-small isn't offered there, so that Day-1 checklist item turned out false.
  - The project lead chose the Kaggle mirror `ashery/chexpert` (D17).
  - Compute is Colab Pro A100, with data prep on the M3 Mac (D18).
  - Presentation is on 2026-11-30, with the project lead working alone, so scope must be cut.
- **2026-11-28** — Direction reset by project lead: LLM tunes the CNN (not labels). $30 AI cap; subset allowed. Repo rewritten; design reviewed by Codex → fixed training settings, 6 paired runs, one primary comparison (Opus tuner vs TPE), audit firewall + pre-registration, prior-only control. Earlier labelling/MRI work archived as appendix in docs/03.
