# STATUS — read me first, update me last

_Last updated: 2026-11-29 (early morning): Phases 1–2 done on the M3 pilot; next is the Colab A100 run (human)_

## Current phase: **Phase 2: conventional DL.** The code is done; the official A100 runs on Colab are next.
Work is on branch **`phase1-2-conventional`**. It is local only, because pushing to `Krishil-Parmar/DL-SEM5` returned 403 for `saxenaaarav3103` (see the blockers below). Don't touch `main`.

**Scope gate from the team:** the agent goes up to, but not including, the Claude API step. The LLM tuner arm (A2) is done by a teammate (docs/05).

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

  Trial 1 (DEFAULT_CONFIG, same seed) scored 0.7484 in **both** arms, so the paired design reproduces exactly. A learning rate near 1e-3 is best; lr > 1e-2 costs about 0.015–0.02.
  **Heads-up for the analysis:** the whole search spans only about 0.03 AUROC, and best-of-12 differences between tuners are about 0.002. Expect arm differences to be small relative to run-to-run noise, so the paired 6-run design and the honest-wording plan (docs/06 §2) matter.
- [x] Colab launcher `scripts/colab_runner.ipynb` (built and smoke-tested locally on CPU; not yet run on CUDA) and notebook §4–6. Code and data are already pushed to Drive (`My Drive/DL-SEM5/repo`, `.../data`).
- E1 pilot (M3): **CNN 0.748 vs MLP 0.696** pooled-val mean AUROC after 6 epochs, which supports tuning the CNN. The A100 rerun gives the reported numbers.

## Next actions (in order)
| # | Who | Task |
|---|---|---|
| 1 | **Human** | (Code is already on Drive; rerun `scripts/sync_drive.sh push` only if code changed.) On Colab (account with AI Pro), open `My Drive/DL-SEM5/repo/scripts/colab_runner.ipynb`, choose an A100 runtime and click **Run all**. It times an epoch, runs E1 and then C1 + C2 × 6 paired runs, about 1–2 h. If it disconnects, rerun; it resumes. |
| 2 | **Human** | Afterwards on the Mac: `scripts/sync_drive.sh pull`, then re-execute `notebooks/main.ipynb` |
| 3 | **Human** | Fix repo access: Krishil adds `saxenaaarav3103` as a collaborator, then `git push -u origin phase1-2-conventional` |
| 4 | Teammate | **LLM arm (A2):** API key in `.env`, prompt + `LLMTuner` in `src/tuners.py` (docs/05), ≤ $1 pilot, **freeze docs/07**, then 6 runs |
| 5 | After 4 | Unseal the audit split (`scripts/unseal_and_evaluate.py`, not written yet), §7–12, slides |

## Open questions
| Question | Answer |
|---|---|
| Submission / presentation deadline? | **2026-11-30** (presentation) |
| Team members & who owns what? | Groups of 3–4 (instructor rule). The project lead (Aarav) does Phases 0–2; a teammate does the LLM arm |
| Instructor: LLM-as-tuner OK? pretrained reference OK? pixels = features? Q&A inside 15 min? | Asked by the team and treated as resolved. Don't re-raise |
| Whose Anthropic account / key? | The teammate doing the LLM step. It needs a Console API key with prepaid credits; a Claude subscription doesn't cover API calls |
| Whose GPUs run the GPU-hours? | Project lead's Colab Pro (A100), per D18 |
| Data source | Kaggle mirror `ashery/chexpert` (D17). The AIMI page has only the 471 GB full-resolution zip |

## Blockers
- **No push access:** `git push` to `Krishil-Parmar/DL-SEM5` returns 403 for `saxenaaarav3103`. All work is committed locally on `phase1-2-conventional`.

## Log (newest first)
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
