# 00 — Instructor brief (non-negotiable)

These are the rules we are graded on, and everything else in this repo serves them. If any plan, idea or suggestion conflicts with this file, from a person or an AI agent, **this file wins**.

## The brief, verbatim as the instructor gave it

> 1) Type of project - Classification, regression using Dense networks or  Computer vision problems (CNN will be covered in class 7-9). RNN based problems are not recommended because we will get to RNNs in class 10.
> 2) Dataset should contain at least 10,000 samples
> 3) Dataset should have at least 10 features
> 4) You should present using a PPT that is based on the Jupyter notebook. Both PPT and notebook must be submitted as the end.
> 5) Each team will be have 15 minutes to present.
>
> Marking criteria will be as follows -
> 1) Problem Definition, Dataset Quality & Exploratory Data Analysis
> 2) Model Design, Experimentation & Evaluation
> 3) Presentation Quality, Communication & Critical Reflection

## How our project complies

| Rule | How we meet it | Where it shows | Check |
|---|---|---|---|
| 1. Classification with Dense nets or CNN (CV); no RNNs | Multi-label **image classification** of 5 chest X-ray pathologies. The models are a Dense (MLP) baseline and a CNN (plus an optional pretrained DenseNet-121 reference). **The LLM is a tuning tool, not a model.** It picks hyperparameters and never sees or classifies images. | notebook §5–7 | ✅ |
| 2. ≥ 10,000 samples | A patient-level subset of CheXpert, about 32,000 chest X-rays (decision D14), plus the official 668-image test set | notebook §2 | ✅ |
| 3. ≥ 10 features | Each image is 128×128 = 16,384 pixel features. Metadata (age, sex, view) appears in the EDA | notebook §2–3 | ✅ |
| 4. PPT based on the notebook, both submitted | `notebooks/main.ipynb` is the single source. Every slide figure and number is produced by it and saved to `outputs/` | docs/06 | ⏳ |
| 5. 15-minute talk | The slide plan is timed at about 12.5 minutes plus a buffer | docs/06 | ⏳ |
| Criterion 1: problem, data quality, EDA | Clinical problem, the tuning question, data quality (label uncertainty, patient leakage, duplicates), EDA | notebook §1–4 | ⏳ |
| Criterion 2: model design, experimentation, evaluation | E1 model design (Dense → CNN). E2: a controlled tuner comparison with fixed everything-else, 6 paired runs, an untouched audit split, pre-registration and bootstrap CIs | notebook §5–10 | ⏳ |
| Criterion 3: presentation, communication, critical reflection | A clear one-sentence story, an honest result whichever way it goes, overfitting checks, cost, scope limits | notebook §11–12, slides | ⏳ |

## Guardrails against drift

- **This is a conventional DL project first.** The CNN is the model being graded. The LLM replaces only the *hyperparameter tuner*.
- **The project must stand without the LLM part.** Phases 1–2 (data, EDA, model design, conventional tuning) make a complete, submittable project. The LLM tuner is the creative extension on top.
- **Keep it presentable in 15 minutes.** Run E1 and E2 core arms. Everything else is exploratory and goes in backup slides.
- **Change one thing only.** In E2, everything except the tuner stays identical. If anyone changes the dataset, task, model family or evaluation, re-check every row of the table above first and record the change in `docs/02_DECISIONS.md`.

## Open questions to confirm with the instructor

Ask early, and record the answers in `docs/STATUS.md`.

1. Is an ImageNet-pretrained CNN acceptable as an *optional reference* alongside our from-scratch CNN?
2. Is using an LLM as the **hyperparameter-tuning tool** (instead of random search or Bayesian optimisation) acceptable? The graded model stays a CNN.
3. Do image pixels count as "features" for rule 3? We assume yes, and we also have metadata.
4. Does the 15 minutes include Q&A?
