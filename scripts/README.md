# scripts/

Heavy or offline jobs go here. They write cached outputs, and `notebooks/main.ipynb` **loads** those outputs.

Implemented in phase order (docs/01 §6). `colab_runner.ipynb` is the Colab launcher for the official L4 runs.

| Script | Phase | What it does | Writes |
|---|---|---|---|
| `verify_data.py` | 0 | Day-1 checklist: counts, columns, patient parsing, test set | Prints a report → log it in docs/STATUS.md |
| `build_subset.py` | 1 | Patient-level subset and splits (`SPLIT_TARGETS`, `SUBSET_SEED`), plus a duplicate check | `data/interim/subset_manifest.parquet` |
| `cache_images.py` | 1 | Grayscale uint8 memmaps at 64 and 128 px for the subset and the test set | `data/processed/` |
| `train_trial.py` | 2 | **One trial:** `config + FIXED_TRAINING + seed`. Logs per-epoch telemetry (train/val loss, val AUROC per task, train−val gap) as JSON and saves the checkpoint. It has optional coach hooks for A3, and it stores audit predictions **sealed** | `outputs/tuning/<arm>/run<k>/trial<t>.json`, `outputs/checkpoints/…` |
| `run_tuner.py` | 2–5 | `--arm {C1_random,C2_tpe,A2_llm_tuner} --run k`. Runs 12 trials, with the tuner choosing each config. The LLM arm follows docs/05: proposals are persisted before training and replayed on resume, and every call goes through `CostTracker` | `trialNN.json`, `proposalNN.json`, `diary.jsonl`, `outputs/logs/api_costs/*.csv` |
| `retrain_selected.py` | 4 | Retrains each run's selected config with 2 fresh seeds | `outputs/tuning/<arm>/run<k>/retrain_*.json` |
| `unseal_and_evaluate.py` | 6 | **Refuses to run unless docs/07 is marked Frozen and every core run is complete.** Computes audit and official_valid AUROC, optimism gaps, paired A2−C2 Wilcoxon plus bootstrap CI, patient-cluster bootstrap, anytime curves and Holm-corrected secondary tests. `--self-test` uses synthetic data only | `outputs/tables/{headline,e2_*}.csv`, `outputs/figures/e2_*.png` |

**`headline.csv` contract.** It has two columns, `key` and `value`. Notebook §12 builds the story sentence from them, so these keys must exist:
- `a2_audit_auroc`, `c2_audit_auroc`
- `diff_mean`, `diff_ci_low`, `diff_ci_high`, `wilcoxon_p` (paired A2 − C2 over 6 runs)
- `a2_optimism_gap`, `c2_optimism_gap`
- `api_usd_total`

**Conventions:**
- Use `argparse`, take paths from `src/config.py`, and pass seeds explicitly.
- Never overwrite outputs; put the run IDs in the file names.
- Make every script resumable: a crashed tuning run continues from its last finished trial.
