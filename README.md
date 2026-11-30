# Can an LLM tune a CNN better than Bayesian optimisation?

This is a university Deep Learning group project: a **conventional CNN** that detects 5 findings on CheXpert chest X-rays, with one twist.

> CNN hyperparameters are normally tuned with random search or Bayesian optimisation. LLMs are now cheap, so we replaced the conventional tuner with **Claude Sonnet 4.6**: it reads the training curves and decides what to try next. **Everything else was kept the same.** Does the CNN end up more accurate on unseen patients, without overfitting the validation set?

**The deliverable is [`notebooks/main.ipynb`](notebooks/main.ipynb).** It loads the cached outputs of the scripts below and runs top to bottom.

## Result

Mean AUROC on 5,001 audit images from 1,708 patients that no tuner ever saw. Each figure is the mean of 6 paired runs. Source: `outputs/tables/headline.csv` and `e2_arms.csv`.

| Tuner | Audit AUROC |
|---|---|
| **LLM tuner (Claude Sonnet 4.6)** | **0.7632** |
| Random search | 0.7624 |
| Bayesian optimisation (Optuna TPE) | 0.7616 |

**Primary, pre-registered comparison:**
- The LLM tuner minus Bayesian optimisation is **+0.0016** (95% CI +0.0005 to +0.0024).
- The LLM tuner was ahead in 5 of 6 paired runs, with exact Wilcoxon **p = 0.0625**.
- The pre-registered rule requires p < 0.05 to call it "better". So the LLM tuner was **slightly ahead but did not clearly beat** Bayesian optimisation.

**Other findings:**
- No tuner over-fitted the validation set: every arm's optimism gap is negative, about −0.01.
- Total API spend: **US$2.78**, against a US$15 cap.
- Scope: one dataset, a 12-trial budget, and a CNN trained from scratch at 128 px.

## Design

| | |
|---|---|
| **Task** | Multi-label classification of Atelectasis, Cardiomegaly, Consolidation, Edema and Pleural Effusion |
| **Data** | CheXpert-v1.0-small (Kaggle mirror `ashery/chexpert`). Patient-level splits: train 22,000 · val_open 2,502 · val_guarded 2,500 · **audit 5,001** (sealed until all runs finished) · official_valid 202 (radiologist labels) |
| **Model design (E1)** | Dense MLP baseline (0.695 validation AUROC) vs 4-block CNN (0.749). The CNN is tuned |
| **Tuners (E2)** | C1 random search · C2 Bayesian optimisation (TPE) · **A2 LLM tuner**. Exploratory: A5 (LLM warm start, then TPE) and A3 (LLM tuner plus an in-training coach) |
| **Fairness** | Every arm has the same search space (6 hyperparameters), fixed training settings, 12 trials × 6 epochs, the same default as trial 1, paired seeds, 6 runs, and the same GPU (NVIDIA L4) |
| **Protocol** | Pre-registered in [`docs/07_PREREGISTRATION.md`](docs/07_PREREGISTRATION.md) before any audit result existed. The audit predictions were unsealed once, after all runs |
| **Privacy** | The LLM sees only hyperparameters and aggregate metrics, never images or patient data |

## Repository

```
notebooks/main.ipynb     the deliverable notebook (EDA, E1, E2, results, reflection)
src/                     data, models, training, tuners (random, TPE, LLM), budget cap, LLM client
scripts/                 heavy jobs and the Colab launcher (see scripts/README.md)
prompts/                 the frozen LLM prompts
outputs/tables, figures  every number and chart the notebook shows
outputs/tuning/          per-trial results and the LLM's tuning diaries
docs/07_PREREGISTRATION.md   the frozen protocol
```

## Reproduce

```bash
pip install -r requirements.txt
cp .env.example .env                            # add ANTHROPIC_API_KEY (LLM arms only)
export DL_GP_DATA_DIR=/path/to/data             # CheXpert-v1.0-small, downloaded separately
for m in labels search_space thresholdout budget tuners; do python -m src.$m; done   # self-tests, no API spend
python scripts/build_subset.py --source /path/to/archive.zip && python scripts/cache_images.py --source /path/to/archive.zip
python scripts/run_tuner.py --arm C2_tpe --run 0           # one tuning run; official runs: scripts/colab_runner.ipynb
```

## Data and ethics

CheXpert is for **research use only, with no redistribution**. The data isn't in this repository. Cite Irvin et al., *CheXpert*, AAAI 2019.
