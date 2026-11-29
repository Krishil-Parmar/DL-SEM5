# AGENTS.md — instructions for AI agents working in this repo

You are joining a university Deep Learning group project that is already under way. Read this whole file before changing anything. The details live in `docs/`.

## 1. Mission

This is a **conventional deep learning project**: a CNN detects 5 pathologies on CheXpert chest X-rays.

The creative twist is in how the CNN gets tuned. Because LLMs are now cheap (the AI budget is **US$15 in total**), we replace the conventional hyperparameter tuner (random search or Bayesian optimisation) with an LLM: Claude Sonnet 4.6 (on Amazon Bedrock), which reads the training curves and decides what to try next.

Everything else stays identical: data, model, search space, trials, epochs and seeds. The test is whether the CNN gets more accurate on held-out patients **without overfitting the validation set**.

Deliverables: **one Jupyter notebook**, plus **a PPT built from it**, presented in **15 minutes**.

## 2. Read in this order
0. `HANDOVER.md` (if present): the latest hand-off between people and agents. Start there.
1. `docs/00_INSTRUCTOR_BRIEF.md`: the grading rules. They are non-negotiable.
2. `docs/STATUS.md`: current phase, next action, open questions and the log.
3. `docs/01_PROJECT_PLAN.md`: hypotheses, data splits, experiments, evaluation, phases, budget and fallbacks.
4. `docs/02_DECISIONS.md`: current decisions (D11–D16 and others) and what they superseded.
5. `docs/05_LLM_TUNER_SPEC.md`: exactly what the LLM sees and returns, API settings and cost control.
6. `docs/07_PREREGISTRATION.md`: the protocol to freeze before any audit result is seen.
7. As needed: `04_DATA_ACCESS` (sources and the Day-1 checklist), `06_PRESENTATION_PLAN` (the story and slides), `03_RESEARCH_NOTES` (evidence and citations).

## 3. Non-negotiables (from the instructor; details in docs/00)
- **Classification with Dense networks or CNNs; no RNNs.** The graded model is a CNN. The LLM is only the tuner; it never sees or classifies images.
- **At least 10,000 samples and at least 10 features.** The subset is about 32k images, and each has 16,384 pixel features.
- **Exactly one notebook (`notebooks/main.ipynb`) plus a PPT built from it.** Every number on a slide comes from the notebook.
- **A 15-minute presentation.** The marking criteria are: (1) problem, data and EDA; (2) model design, experimentation and evaluation; (3) presentation and critical reflection.

If a change would break any of these, **stop and ask the humans**.

## 4. Do
- **Work through the phases in order** (docs/01 §6). Phase 2 (conventional model and conventional tuners) must work, making the project submittable, **before** any LLM work starts.
- **Enforce fairness in code.** Every arm uses `src/search_space.py`: the same `SEARCH_SPACE`, `FIXED_TRAINING`, `DEFAULT_CONFIG` as trial 1, `TRIALS_PER_RUN`, and paired seeds. Only the tuner differs.
- **Split by patient.** Check for duplicate images across splits before freezing.
- **Route every LLM call through `src/budget.CostTracker`.** Call `check_before` with a worst-case estimate, then `add` with the real usage. The **US$15 cap is hard.**
- **Send the LLM only metrics and hyperparameters** (docs/05). Save every LLM diagnosis and rationale to the tuning diary under `outputs/tuning/`.
- **Pilot before scaling.** Time one epoch, then run one tuning run per arm (≤ $1 of API spend for the LLM pilot), and only then the full set of repeats.
- **Freeze docs/07** (prompts, splits, selection rule and the primary comparison) **before** anyone looks at audit numbers.
- **Report uncertainty.** Give the paired A2−C2 difference over 6 runs with a CI and a Wilcoxon test. Keep evaluation noise (patient bootstrap) separate. Label exploratory results as exploratory.
- **Keep heavy jobs in `scripts/`.** They write to `data/processed/` and `outputs/`, and the notebook **loads** those outputs, so it runs top to bottom.
- **Save every figure and table used on a slide** to `outputs/figures/` or `outputs/tables/`, with descriptive names.
- **Record decisions** in `docs/02_DECISIONS.md` and progress in `docs/STATUS.md` (see §7).

## 5. Don't
- ❌ Don't send images, reports, patient IDs, paths or any CheXpert data to an LLM or API, only aggregate metrics and hyperparameters.
- ❌ Don't let any tuner (or person choosing prompts or arms) see the **audit** split or the official test set before docs/07 is frozen and all core runs are done. Never select anything by audit or test score.
- ❌ Don't give the LLM arm advantages the conventional arms lack: no larger search space, no extra trials or epochs, no different default, no pruning that the others don't get.
- ❌ Don't change prompts after the freeze. A change means a new version, a rerun of every affected run, and an amendment in docs/07.
- ❌ Don't exceed US$15 of API spend, and don't bypass `CostTracker`. If you hit `BudgetExceeded`, stop and ask.
- ❌ Don't type numbers into slides or the notebook by hand. Don't present an exploratory arm as the headline. Never claim "many-fold" gains or "proves". Use the honest wording in docs/06 §2 whichever way the result goes.
- ❌ Don't commit or upload data, checkpoints or `.env`. The CheXpert licence forbids redistribution.
- ❌ Don't add new datasets, RNNs, transformers as the classifier, or experiments beyond docs/01 without asking. Scope creep breaks the 15-minute limit.
- ❌ Don't create a second deliverable notebook. Scratch work goes in `notebooks/scratch/`, which git ignores.

## 6. Stop and ask a human when…
- a gate in docs/01 §6 can't be met, or a Day-1 checklist item turns out false;
- an epoch takes far longer than ~60 s, or the GPU plan clearly won't fit;
- the budget, an API key or account access blocks progress;
- you're tempted to change the dataset, task, model family, search space, metric or evaluation protocol;
- results look suspicious (audit AUROC ≫ validation AUROC, AUROC > 0.95, or huge per-run swings).

## 7. Handover protocol (every session)
- **Start:** read `docs/STATUS.md` and take the first unchecked next action.
- **End:**
  - update `docs/STATUS.md`: tick what's done, refresh the next actions, and add one **Log** entry with the date, what changed, any numbers and any blockers;
  - add any decision to `docs/02`;
  - leave the notebook runnable top to bottom.

## 8. Environment and tools
- **Python and dependencies:** Python ≥ 3.10. Run `pip install -r requirements.txt` (Colab and Kaggle already have torch). Run the self-tests with `python -m src.labels`, `python -m src.search_space`, `python -m src.thresholdout` and `python -m src.budget`.
- **Data location:** set `DL_GP_DATA_DIR` to the data folder (Drive on Colab), and copy the memmaps to local disk before training.
- **LLM credentials:** Amazon Bedrock via `AWS_PROFILE=VELM` locally; Colab Secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`) on Colab (D20). Never print or commit them.
- **Notebook outputs embed X-ray images:** keep the `nbstripout` git filter installed and *required* in every clone (`nbstripout --install && git config filter.nbstripout.required true`).
- **Claude API:** docs/05 lists the verified model IDs, prices, the effort rules and structured outputs. If you are Claude Code, load the `claude-api` skill before writing API code. Never guess SDK signatures.

## 9. Repo map
```
AGENTS.md / CLAUDE.md   agent instructions (CLAUDE.md imports this file)
README.md               human overview
docs/                   00 brief · 01 plan · 02 decisions · 03 research · 04 data · 05 LLM tuner spec ·
                        06 presentation · 07 pre-registration · STATUS
notebooks/main.ipynb    THE deliverable notebook (section skeleton)
src/                    config · labels · search_space · data · models · train · tuners (C1, C2, LLMTuner) ·
                        llm_client (Bedrock) · budget · thresholdout · chexpert_io   (most have `python -m src.X` self-tests)
scripts/                heavy/offline jobs + colab_runner.ipynb launcher (see scripts/README.md)
prompts/                versioned, frozen LLM prompts
data/                   raw · interim · processed (git-ignored)
outputs/                figures · tables · tuning (diaries, trial histories) · logs (api_costs.csv) · checkpoints (ignored)
presentation/           the PPT
```
