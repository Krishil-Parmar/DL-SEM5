# 06 — Presentation plan (15 minutes)

The instructor's rule: *"present using a PPT that is based on the Jupyter notebook. Both PPT and notebook must be submitted."*

- Every chart, table and number on a slide comes from `notebooks/main.ipynb`, which saves them to `outputs/figures/` and `outputs/tables/`.
- Slide titles follow the notebook section numbers.
- Aim for **about 12.5 minutes of talking**. Check whether Q&A counts toward the 15 minutes (docs/00).

## 1. The story (the team's framing)

> *"This is a conventional deep learning project — a CNN that detects 5 diseases on chest X-rays. Normally its
> hyperparameters are tuned with **[Bayesian optimisation / random search]**, methods used for more than a decade.
> But LLMs are now cheap — our entire AI spend was **$[A]**. So instead of the conventional tuner, we let an LLM
> (**Claude Sonnet 4.6**) **read the training curves and decide what to try next**. With everything else kept the
> same — data, model, search space, number of trials, epochs and seeds — the LLM-tuned CNN scored **[B]** mean
> AUROC on patients no tuner had ever seen, versus **[C]** for Bayesian optimisation: **[+D]** (95% CI **[E]**),
> and it did so **without overfitting the validation set** (optimism gap **[F]** vs **[G]**). This suggests that
> tuning practices used in deep learning for years may need revisiting now that reasoning models cost cents."*

## 2. Rules for filling the blanks (non-negotiable)

- Every blank comes from `outputs/tables/headline.csv`, which notebook §8 produces after the audit is unsealed (docs/07). **Never type a number by hand.**
- Report the **primary, pre-registered comparison (A2 vs C2)** even if an exploratory arm looks better. Exploratory wins are mentioned as exploratory.
- Choose the wording from the result. All three versions are good talks:

| Result | Headline wording |
|---|---|
| **Better.** The CI excludes 0 and the Wilcoxon p < 0.05 | "…results were better by +D AUROC with everything else kept the same… this suggests conventional tuning may be holding DL back, at least at small tuning budgets." |
| **Similar.** The CI includes 0 | "…the LLM matched a decade-old optimiser but didn't beat it; it got there in [k] fewer trials / for $[A]. Conventional methods are stronger than the hype suggests. Here's where the LLM helped and where it didn't." |
| **Worse** | "…conventional tuning won under this budget. Reading curves isn't enough: [reason from the diary]. That's a useful reality check on 'LLMs will replace ML engineers'." |

- **Scope of the claim.** Always add one scoping sentence: "one dataset, 12-trial budget, CNN from scratch". Never say "many-fold" or "proves".
- **Overfitting.** If H2 fails, meaning the LLM's gains came with a larger optimism gap, say so. That finding is the point of the audit split.

## 3. Slides

| # | Slide | Notebook § | Criterion | Time |
|---|---|---|---|---|
| 1 | Title and the one-line story | 0 | 3 | 0:20 |
| 2 | The problem: chest X-ray detection, and why tuning matters | 1 | 1 | 0:50 |
| 3 | The twist: LLMs are cheap now; can one tune better than BO? Hypotheses H1–H2 | 1 | 1 | 0:50 |
| 4 | Dataset: CheXpert subset, patient-level splits, the **audit split** idea, compliance with the brief | 2, 4 | 1 | 1:00 |
| 5 | EDA: label prevalence and uncertainty, views, demographics, example images | 3 | 1 | 1:00 |
| 6 | Conventional model design, E1: Dense → CNN (→ DenseNet reference) | 5 | 2 | 1:00 |
| 7 | The fair fight: what's fixed, what's tuned, the contestants (C1, C2, A2) | 6 | 2 | 1:00 |
| 8 | How the LLM tuner works: one real prompt-and-response excerpt from the tuning diary | 7 | 2–3 | 1:00 |
| 9 | **Headline result:** audit AUROC per arm, paired differences with CI | 8 | 2 | 1:30 |
| 10 | Anytime curves: best-so-far vs trials | 8 | 2 | 0:45 |
| 11 | Overfitting check: optimism gaps, plus the Thresholdout result if run | 9 | 2 | 0:50 |
| 12 | Cost: $ and GPU-hours per arm | 10 | 2–3 | 0:40 |
| 13 | Critical reflection | 11 | 3 | 1:00 |
| 14 | Conclusion: the story sentence, filled in honestly | 12 | 3 | 0:35 |
| 12b | **Two more ideas, exploratory:** LLM warm start + TPE (A5), and an in-run coach (A3), each vs its matched arm, Holm-corrected. One coach decision quoted from the diary | 8 | 2–3 | 0:45 |
| B | Backup: radiologist-test confirmation, exploratory arms A0/A1/A3/A4, per-task tables, pre-registration | — | — | — |

## 4. Critical reflection points (criterion 3)

- **Scope.** One dataset, a CNN trained from scratch at 128 px, and a 12-trial budget. Results may differ with larger budgets, where Bayesian optimisation tends to catch up.
- **Prior knowledge vs reasoning.** Did the LLM win by knowing CheXpert folklore or by reading curves? Use A0 if it was run; otherwise state it as a limitation.
- **Statistical power.** Six paired runs give modest power. Keep evaluation noise and search variability separate.
- **Labels.** Audit labels come from a rule-based labeller. Radiologist test confirmation is small (500 studies).
- **Overfitting and the audit firewall.** Explain why the pre-registration mattered.
- **Cost and access.** Cents per tuning run versus GPU-hours. What changes if API prices rise?
- **Privacy.** The LLM saw only numbers, never patient data. This is a general design pattern.

## 5. Style

- One idea per slide, with large plain-English chart labels.
- Every comparison shows confidence intervals.
- Rehearse with a timer and split the slides between speakers.
