# scripts/

Heavy or offline jobs go here. They write cached outputs, and `notebooks/main.ipynb` **loads** those outputs.

`colab_runner.ipynb` is the Colab launcher for the official L4 runs.

| Script | What it does | Writes |
|---|---|---|
| `build_subset.py` | Data verification, then the patient-level subset and splits (`SPLIT_TARGETS`, `SUBSET_SEED`) | `data/interim/subset_manifest.parquet`, `outputs/tables/{data_verification,dataset_counts,split_summary}.csv` |
| `cache_images.py` | Decodes every subset image once into grayscale uint8 memmaps at 128 and 64 px | `data/processed/` |
| `check_duplicates.py` | Looks for duplicate or near-duplicate images, above all ones that cross a split | `outputs/tables/duplicate_*.csv` |
| `time_epoch.py` | Times one training epoch on the full train split (the GPU-budget gate) | `outputs/tables/epoch_timing.csv` |
| `run_e1.py` | E1 model design: Dense (MLP, 64 px) vs CNN (cnn4, 128 px) | `outputs/tables/e1_models.csv`, `outputs/figures/e1_learning_curves.png` |
| `run_tuner.py` | One tuning run: `--arm {C1_random,C2_tpe,A2_llm_tuner,A5_llm_tpe_hybrid,A3_llm_coach} --run k`. Runs 12 trials × 6 epochs, with the tuner choosing each config. It is resumable. In the LLM arms, proposals are saved before training and replayed on resume, and every call goes through `src/budget.CostTracker`. Audit predictions are written **sealed** | `outputs/tuning/<arm>/run<k>/{trialNN,proposalNN}.json`, `diary.jsonl`, `outputs/logs/api_costs/*.csv` |
| `unseal_and_evaluate.py` | **Refuses to run unless the pre-registered protocol is marked Frozen and every core run is complete.** Computes audit and official_valid AUROC, optimism gaps, paired A2−C2 Wilcoxon plus bootstrap CI, patient-cluster bootstrap, anytime curves and Holm-corrected secondary tests. `--self-test` uses synthetic data only | `outputs/tables/{headline,e2_*}.csv`, `outputs/figures/e2_*.png` |
| `colab_runner.ipynb` | Colab launcher for the official runs on an NVIDIA L4: data copy, timing gate, queued tuning runs (3 in parallel) and the one-time unseal | everything above, on Google Drive |
| `sync_drive.sh` | Syncs code and data caches to Google Drive, and pulls Colab results back | — |

**`headline.csv` contract.** It has two columns, `key` and `value`. Notebook §12 builds the story sentence from them, so these keys must exist:
- `a2_audit_auroc`, `c2_audit_auroc`
- `diff_mean`, `diff_ci_low`, `diff_ci_high`, `wilcoxon_p` (paired A2 − C2 over 6 runs)
- `a2_optimism_gap`, `c2_optimism_gap`
- `api_usd_total`

**Conventions:**
- Use `argparse`, take paths from `src/config.py`, and pass seeds explicitly.
- Never overwrite outputs; put the run IDs in the file names.
- Make every script resumable: a crashed tuning run continues from its last finished trial.
