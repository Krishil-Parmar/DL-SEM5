# Detecting 5 findings on chest X-rays with a CNN (CheXpert)

This is a university Deep Learning group project. A **convolutional neural network trained from scratch** classifies frontal chest X-rays from the CheXpert dataset for 5 findings: **Atelectasis, Cardiomegaly, Consolidation, Edema and Pleural Effusion**. It is a multi-label task: one image can show several findings.

**The deliverable is [`notebooks/main.ipynb`](notebooks/main.ipynb).** It covers the data and EDA, the model design, training, tuning, evaluation and reflection, and it runs top to bottom from the cached outputs of the scripts below.

## Data

- **Source:** CheXpert-v1.0-small (Stanford; Kaggle mirror `ashery/chexpert`). Frontal views only, downsampled to **128×128 grayscale** (16,384 pixel features per image).
- **Labels:** the CheXpert labeller gives positive, negative or *uncertain* labels. How to treat uncertain labels (as 0, as 1, or ignored) is a tuned hyperparameter.
- **Splits by patient**, so no patient appears in two splits:

| Split | Images | Patients | Used for |
|---|---|---|---|
| train | 22,000 | 7,398 | training the CNN |
| val_open + val_guarded | 5,002 | 1,658 | validation and model selection |
| **audit** | **5,001** | **1,708** | final evaluation only: sealed until all training and tuning had finished |
| official_valid | 202 | 200 | radiologist-labelled confirmation set |

## Model

- **Architecture (`cnn4`):** 4 convolutional blocks (each 2 × [3×3 conv → BatchNorm → ReLU], then max-pooling), with widths 32-64-128-256. Then global average pooling, dropout and a linear layer to 5 outputs. About **1.17 M parameters**.
- **Training:** sigmoid outputs with binary cross-entropy, AdamW, batch size 64, 1 warmup epoch then cosine decay, 6 epochs per training run, and data augmentation.
- **Baseline (E1):** a dense network (MLP, 64 px, 2.2 M parameters) trained the same way. The CNN won clearly:

| Model | Validation mean AUROC |
|---|---|
| Dense MLP | 0.695 |
| **CNN** | **0.749** |

## Results

The final CNNs were evaluated on the **audit split**: 5,001 images from patients never used for training or model selection. The numbers below are the mean over 30 independently tuned models (`outputs/tables/e2_runs.csv`).

| Finding | Audit AUROC |
|---|---|
| Cardiomegaly | 0.846 |
| Pleural Effusion | 0.843 |
| Edema | 0.792 |
| Consolidation | 0.688 |
| Atelectasis | 0.644 |
| **Mean of 5** | **0.763** (range 0.759–0.765) |
| Radiologist-labelled set (202 images) | 0.837 |

Validation scores were about 0.01 *lower* than audit scores, so model selection did not over-fit the validation set.

## Hyperparameter tuning (including an LLM add-on)

Six hyperparameters were tuned:
- learning rate;
- weight decay;
- dropout;
- label smoothing;
- augmentation strength;
- uncertain-label policy.

Every tuner got the same budget: 12 trials × 6 epochs per run, 6 paired runs, the same starting configuration and the same GPU (NVIDIA L4). The conventional tuners were **random search** and **Bayesian optimisation** (Optuna TPE).

**Add-on experiment:** we also let an LLM, **Claude Sonnet 4.6**, act as the tuner. It reads the training curves and proposes the next configuration. It sees only hyperparameters and aggregate metrics, never images or patient data. The comparison was pre-registered in [`docs/07_PREREGISTRATION.md`](docs/07_PREREGISTRATION.md) before any audit result existed.

| Tuner | Audit mean AUROC |
|---|---|
| LLM tuner | 0.7632 |
| Random search | 0.7624 |
| Bayesian optimisation | 0.7616 |

The LLM tuner minus Bayesian optimisation is +0.0016 (95% CI +0.0005 to +0.0024). The LLM was ahead in 5 of 6 paired runs, with Wilcoxon p = 0.0625. So it was **slightly ahead but did not clearly beat** Bayesian optimisation; in practice, all three tuners land the CNN in the same place. Total LLM cost was US$2.78.

## Repository

```
notebooks/main.ipynb     the deliverable notebook
src/                     data loading, labels, the CNN and MLP, training loop, tuners, LLM client, budget cap
scripts/                 data preparation, training/tuning jobs, evaluation, Colab launcher (see scripts/README.md)
prompts/                 the frozen LLM tuner prompts
outputs/tables, figures  every number and chart the notebook shows
outputs/tuning/          per-trial training results and the LLM's tuning diaries
docs/07_PREREGISTRATION.md   the frozen evaluation protocol
```

## Reproduce

```bash
pip install -r requirements.txt
export DL_GP_DATA_DIR=/path/to/data             # CheXpert-v1.0-small, downloaded separately
python scripts/build_subset.py --source /path/to/archive.zip     # patient-level subset and splits
python scripts/cache_images.py --source /path/to/archive.zip     # 128 px / 64 px image caches
python scripts/run_e1.py                                         # MLP vs CNN
python scripts/run_tuner.py --arm C2_tpe --run 0                 # one tuning run (12 trials)
# LLM tuner arms only: cp .env.example .env and add ANTHROPIC_API_KEY
# Official runs: scripts/colab_runner.ipynb (Colab, NVIDIA L4)
```

## Data and ethics

CheXpert is for **research use only, with no redistribution**. The data isn't in this repository. Cite Irvin et al., *CheXpert*, AAAI 2019.
