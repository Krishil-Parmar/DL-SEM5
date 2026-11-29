# Can an LLM tune a CNN better than Bayesian optimisation?

This is a university Deep Learning group project: a **conventional CNN** for chest X-ray classification on CheXpert, with one creative twist.

> Normally a CNN's hyperparameters are tuned with random search or Bayesian optimisation. LLMs are now cheap (our whole AI budget is **US$15**), so we replace the conventional tuner with **Claude Sonnet 4.6** (on Amazon Bedrock), which reads the training curves and decides what to try next. **Everything else is kept the same.** Does the CNN end up more accurate on unseen patients, without overfitting the validation set?

| | |
|---|---|
| **Task** | Multi-label image classification of 5 pathologies: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion |
| **Data** | A patient-level subset of about 32k CheXpert chest X-rays (train / val_open / val_guarded / **audit**), plus the official radiologist-labelled test set |
| **Models** | Dense (MLP) baseline → CNN trained from scratch (→ optional pretrained DenseNet-121 reference) |
| **Tuners compared** | Random search · Bayesian optimisation (Optuna TPE) · **LLM tuner (Claude Sonnet 4.6)**. Exploratory: prior-only LLM, Haiku tuner, in-run coach, Thresholdout guard |
| **Fairness** | Same search space, fixed training settings, 12 trials × 6 epochs, same starting config, 6 paired runs |
| **Primary result** | Audit mean AUROC: LLM tuner vs Bayesian optimisation, a pre-registered paired comparison |
| **Overfitting check** | An untouched audit split, plus an "optimism gap" for every tuner |
| **Privacy** | The LLM sees only metrics and hyperparameters, never images or patient data |
| **Deliverables** | `notebooks/main.ipynb` and a PPT built from it (15-minute talk) |

## Status
See **[docs/STATUS.md](docs/STATUS.md)**. We are currently in **Phase 0: data access**.

## Start here
- **Team:** this README → [docs/00_INSTRUCTOR_BRIEF.md](docs/00_INSTRUCTOR_BRIEF.md) → [docs/01_PROJECT_PLAN.md](docs/01_PROJECT_PLAN.md) → [docs/06_PRESENTATION_PLAN.md](docs/06_PRESENTATION_PLAN.md)
- **AI agents:** [AGENTS.md](AGENTS.md) (Claude Code reads it via `CLAUDE.md`)

## Docs
| File | Purpose |
|---|---|
| [00_INSTRUCTOR_BRIEF](docs/00_INSTRUCTOR_BRIEF.md) | The instructor's rules verbatim, a compliance table, guardrails against drift |
| [01_PROJECT_PLAN](docs/01_PROJECT_PLAN.md) | Hypotheses, splits, experiments, evaluation, phases, compute and API budget, fallbacks |
| [02_DECISIONS](docs/02_DECISIONS.md) | Decision log: why CheXpert, why LLM-as-tuner, the fairness protocol, the $15 cap |
| [03_RESEARCH_NOTES](docs/03_RESEARCH_NOTES.md) | Evidence on LLM tuners vs Bayesian optimisation, overfitting in tuning, CheXpert facts |
| [04_DATA_ACCESS](docs/04_DATA_ACCESS.md) | Data sources, licence, Day-1 checklist, how the subset is built |
| [05_LLM_TUNER_SPEC](docs/05_LLM_TUNER_SPEC.md) | What the LLM sees and returns, API settings, cost control |
| [06_PRESENTATION_PLAN](docs/06_PRESENTATION_PLAN.md) | The story script, rules for filling in the blanks honestly, the slide plan |
| [07_PREREGISTRATION](docs/07_PREREGISTRATION.md) | The protocol, frozen before any audit result is seen |
| [STATUS](docs/STATUS.md) | Current phase, next actions, open questions, session log |

## Quick start
```bash
pip install -r requirements.txt                 # Colab/Kaggle: torch preinstalled
cp .env.example .env                            # add ANTHROPIC_API_KEY (LLM phase only)
export DL_GP_DATA_DIR=/path/to/data             # Colab: a Google Drive folder
for m in labels search_space thresholdout budget; do python -m src.$m; done   # self-tests
```

## Data and ethics
CheXpert is for **research use only, with no redistribution**. Never commit or share the data. The LLM tuner receives only aggregate metrics. Cite Irvin et al., *CheXpert*, AAAI 2019.
