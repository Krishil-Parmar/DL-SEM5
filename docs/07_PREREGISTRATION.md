# 07 — Pre-registration (fill in, then FREEZE before any audit result is seen)

This page exists so that nobody — human or agent — can tune the *study* to the results. Once the
"Frozen" box is signed, the items below cannot change. If something must change, add an amendment at the
bottom with the date and reason, and treat affected results as exploratory.

| Item | Value (fill in at end of Phase 3) |
|---|---|
| Git commit hash of frozen code + prompts | |
| Subset & split seed, image counts per split | `SUBSET_SEED = 2026`; counts: |
| Fixed training settings | `src/search_space.FIXED_TRAINING` at the commit above |
| Search space & default | `src/search_space.SEARCH_SPACE`, `DEFAULT_CONFIG` at the commit above |
| Trials × epochs per run | 12 × 6 |
| Core arms & repeats | C1_random, C2_tpe (TPE n_startup_trials=4), A2_opus_tuner × 6 paired runs (seeds 0–5) |
| Prompt files + versions | `prompts/tuner_system_v1.md`, … |
| Model IDs & effort | `claude-opus-5-5`, effort low, max_tokens 4000 |
| Selection rule | best validation mean AUROC within the arm's allowed validation view |
| **Primary outcome** | audit mean AUROC of selected checkpoint; paired difference A2 − C2 over 6 runs; Wilcoxon signed-rank, α = 0.05, two-sided |
| Secondary (Holm-corrected) | optimism gap; fresh-seed retrain AUROC; A2 vs C1; radiologist test AUROC; exploratory arms |
| Evaluation labels | audit: CheXpert labeller, uncertain → 0; test: radiologist majority, study-level (max over views) |
| Exploratory arms planned | A0, A1, A4, A3 (in this order, budget permitting) |
| What we will say if A2 is better / equal / worse | see docs/06 §2 — copy the chosen wording rules here |

- [ ] **Frozen** — date: ________ signed by (team members): ________________
- [ ] Audit predictions unsealed — date: ________ (only after all core runs are complete)

## Amendments
_(none)_
