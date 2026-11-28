# STATUS — read me first, update me last

_Last updated: 2026-11-28 — repo re-planned around the LLM-as-tuner idea_

## Current phase: **Phase 0 — Access & verification** (nothing downloaded or trained yet)

## Done
- [x] Instructor brief + compliance table (docs/00)
- [x] Direction set: conventional CNN on CheXpert; LLM replaces the hyperparameter tuner (D11–D16)
- [x] Plan (docs/01), LLM tuner spec (docs/05), presentation story + rules (docs/06), pre-registration template (docs/07)
- [x] Fairness/overfitting/budget code with self-tests: `src/search_space.py`, `src/thresholdout.py`, `src/budget.py`, `src/labels.py`, `src/config.py`
- [x] Design critiqued by Codex (GPT-6 Astra); fixes adopted (D13–D15)
- [x] Notebook skeleton (`notebooks/main.ipynb`)

## Next actions (in order)
| # | Who | Task | Ref |
|---|---|---|---|
| 1 | **Human** | Register at Stanford AIMI; download CheXpert-v1.0-small; get test labels + test images | docs/04 |
| 2 | **Human** | Ask the instructor the 4 open questions (esp. "LLM as the tuning tool" OK?) | docs/00 |
| 3 | **Human** | Create an Anthropic API key for the project; agree whose account; budget = **US$30 hard cap** | docs/05 |
| 4 | **Human** | `git init` + private remote (`.gitignore` is ready — never push data) | — |
| 5 | Agent | Day-1 checklist incl. duplicate check + **one-epoch timing pilot** | docs/04 |
| 6 | Agent | Phase 1: `scripts/build_subset.py`, image caches, notebook §1–4 | docs/01 §6 |
| 7 | Agent | Phase 2: E1 (MLP vs CNN), training harness with per-epoch telemetry, C1 + C2 tuners | docs/01 §4 |

## Open questions
| Question | Answer |
|---|---|
| Submission / presentation deadline? | **2026-11-30** (presentation) |
| Team members & who owns what? | Groups of 3–4 (instructor rule). In practice the project lead (Aarav) does all the work |
| Instructor: LLM-as-tuner OK? pretrained reference OK? pixels = features? Q&A inside 15 min? | Asked by the team; treated as resolved. Don't re-raise |
| Whose Anthropic account / key? | Project lead's. Needs a Console API key with prepaid credits (a Claude subscription doesn't cover API calls) |
| Whose GPUs run the GPU-hours? | Project lead's Colab Pro (A100), per D18 |
| Data source | Kaggle mirror `ashery/chexpert` (D17). The AIMI page has only the 471 GB full-resolution zip |

## Log (newest first)
- **2026-11-28 (evening)** — Phase 0 access work.
  - The AIMI CheXpert page has only the full-resolution `CheXpert-v1.0.zip` (471.12 GB) plus the cheXbert/visualCheXbert CSVs. CheXpert-v1.0-small isn't offered there, so that Day-1 checklist item turned out false.
  - The project lead chose the Kaggle mirror `ashery/chexpert` (D17).
  - Compute is Colab Pro A100, with data prep on the M3 Mac (D18).
  - Presentation is on 2026-11-30, with the project lead working alone, so scope must be cut.
  - Blocker: the dataset isn't downloaded yet, and there's no API key yet.
- **2026-11-28** — Direction reset by project lead: LLM tunes the CNN (not labels). $30 AI cap; subset allowed. Repo rewritten; design reviewed by Codex → fixed training settings, 6 paired runs, one primary comparison (Opus tuner vs TPE), audit firewall + pre-registration, prior-only control. Earlier labelling/MRI work archived as appendix in docs/03.
