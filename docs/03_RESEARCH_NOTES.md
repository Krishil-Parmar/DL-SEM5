# 03 — Research notes: can an LLM tune a CNN better than conventional methods?

Compiled 2026-11-28 from research agents, web searches and a Codex (GPT-6 Astra) critique. Tags:
- **[verified]**: checked first-hand.
- **[cited]**: from the linked source, not re-checked.
- **[unverified]**: flagged as uncertain.

Many 2026 sources are preprints, so treat their numbers as indicative.

## 1. LLM tuners vs conventional hyperparameter optimisation

| Finding | Source |
|---|---|
| GPT-4 Turbo beat random search on 81% of tasks at 10 evaluations. At 100 evaluations, GP-based Bayesian optimisation ranked best. | Zhang et al. 2023, https://arxiv.org/html/2312.04528v2 [cited] |
| AgentHPO on ResNet-18 / CIFAR-10 with 10 trials: GPT-4 85.18%, random search 77.35%, best-of-100 random 85.05%. No Bayesian-optimisation baseline. | https://arxiv.org/html/2402.01881v1 [cited] |
| LLAMBO ranked best early on 3 of 5 model families vs TPE, SKOpt and SMAC, but lost to TPE in an independent re-test. | https://arxiv.org/html/2402.03921v1 ; https://arxiv.org/html/2603.24647v5 [cited] |
| **Budget-matched study:** the LLMs' early lead came from a good default config. Seeded random search tied by 5 evaluations and won by 12. | https://arxiv.org/abs/2606.21641 [cited] → why every arm here starts from the same default |
| About 300 trials: TPE and CMA-ES beat pure LLM agents. Opus 4.6 editing code roughly tied TPE. The best method was a CMA-ES + LLM hybrid. | https://arxiv.org/html/2603.24647v5 [cited] |
| AgentHPOBench (5 steps): Claude Sonnet 4.6 scored 0.407 normalised vs −0.034 for random and −0.113 for TPE. On an already-tuned CIFAR-10 setup, no agent gained more than 1 point. | https://arxiv.org/pdf/2607.29626 [cited] |
| Removing training logs from the prompt cut LLM tuner performance from 0.148 to 0.052. **Curve information matters.** | https://arxiv.org/pdf/2607.29626 [cited] |
| MLGym: most agent gains came from hyperparameter tuning, not new ideas. | https://arxiv.org/html/2502.14499v1 [cited] |
| Stronger models win at editing code (e.g. MLE-bench, Llama-405B 3.3% vs o1-preview 17.1%). In a fixed search space, model scale mattered little. | https://github.com/openai/mle-bench ; https://arxiv.org/html/2603.24647v5 [cited] |
| **No published Haiku-vs-Opus tuning comparison** was found. | [unverified gap] |

**Takeaways for our design:**
- LLMs have a real chance at **small budgets (about 12 trials)**.
- The advantage tends to fade with more trials.
- A fair comparison needs the same default, the same space and a properly configured Bayesian-optimisation baseline.

## 2. LLMs controlling training while it runs (A3, exploratory)

- **Interactive Training.** An LLM agent read log summaries and halved, doubled or kept the learning rate. It stabilised one run that started with too high a learning rate. That is one reported case. https://arxiv.org/pdf/2510.02297 [cited]
- **AI Training Manager.** An LLM reasons over training telemetry, but only acts within a predefined set of actions checked by a deterministic verifier (bounded closed-loop control). https://arxiv.org/pdf/2606.29871 [cited]
- **Conventional analogues:**
  - Population-based training adapts hyperparameters during training through population comparisons and random perturbation. https://arxiv.org/pdf/2003.06212
  - AdaLRS (non-LLM) adapts the learning rate from the slope of the loss. https://arxiv.org/pdf/2506.13274
- **No head-to-head LLM-coach vs PBT benchmark was found.**

## 3. Overfitting the validation set during tuning

- **Two kinds of overfitting.** Tuning overfits validation through *selection* (many configs, one looks lucky) and *adaptivity* (Bayesian optimisation tailors its proposals to the validation split). https://link.springer.com/chapter/10.1007/978-3-031-91398-3_14 [cited]
- **Size of the effect.** Tuning on the test set gives real but often mild overfitting, smaller than the variation from data splits. https://arxiv.org/pdf/2610.05902 [cited]
- **Reusable holdout (Thresholdout).** The holdout is consulted only when it disagrees with the free side. The guarantees come from differential privacy and hold for statistical queries. https://arxiv.org/abs/1506.02629 [cited]
  - No application to LLM tuning agents was found. [unverified gap]
  - Our use of it is a heuristic adaptation, measured rather than assumed (D15).
- **Why this matters here.** An LLM reads *every* number it is given, so it could overfit more than TPE. That is why we use the audit split and the optimism gap.

## 4. CheXpert facts used in the design

- **Dataset:** 224,316 chest radiographs from 65,240 patients. Labels come from a rule-based report labeller, with uncertain = −1.
- **Test set:** 500 studies labelled by a 5-radiologist majority; labels are public at https://github.com/rajpurkarlab/cheXpert-test-set-labels.
- **Uncertainty policy:** the choice matters by pathology. U-Ones was best for atelectasis and edema (Irvin et al. 2019, https://ar5iv.labs.arxiv.org/html/1901.07031). An LLM may "know" this, which is why we run the prior-only control A0.
- **Label quality:** report-derived labels are imperfect. Radiologists reading reports and radiologists reading images agree only at κ 0.31–0.43 (VisualCheXbert, https://ar5iv.labs.arxiv.org/html/2102.11467). The audit split measures agreement with labeller labels, and the radiologist test set is the confirmation.

## 5. Cost reference (Anthropic first-party pricing, verified 2026-11-28)

| Model | Input / output ($ per million tokens) | Notes |
|---|---|---|
| Haiku 5.5 (`claude-haiku-5-5`) | $0.10 / $0.50 | |
| Opus 5.5 (`claude-opus-5-5`) | $4 / $20 | Thinking can't be disabled; use effort "low" |

- A typical tuner call is about 4–5k input tokens and up to 4k output tokens, which costs about $0.06–0.10 on Opus and under $0.003 on Haiku.
- The project cap is **US$30** (enforced in `src/budget.py`). The breakdown is in docs/01 §7.

---

## Appendix A — Earlier directions that were researched and rejected (keep for the reflection slide)

- **LLM as report labeller.** The LLM would re-label CheXpert Plus reports, and the CNN would train on those labels.
  - Evidence: LLMs label reports better than rule-based tools (GPT-4 micro-F1 0.975 vs 0.931 for the CheXpert labeller, https://ar5iv.labs.arxiv.org/html/2402.12298). But downstream CNN gains are only about 0.01–0.04 AUROC (https://ar5iv.labs.arxiv.org/html/2104.00793 ; https://arxiv.org/html/2403.04024v2).
  - It also needed permission to send reports to an API.
  - Rejected because it isn't the project lead's idea (D11).
- **LLM/VLM reading images directly.** General VLMs are poor at medical images. GPT-4V's chest X-ray PPV is about 12% (https://arxiv.org/html/2403.15528v2). Anthropic's docs say Claude "is not designed to interpret complex diagnostic scans such as CTs or MRIs" [verified].
- **Other datasets screened:**
  - NIH ChestX-ray14: CC0, no reports.
  - Snapshot Serengeti: wildlife.
  - xView3-SAR: radar, terabyte-scale.
  - RAD-DAR: radar, 17k samples, CC BY 4.0, 92 MB. https://www.kaggle.com/datasets/iroldan/real-doppler-raddar-database
  - RadioML: RF signals.
  - HyperKvasir: endoscopy.
  - MIMIC-CXR and PadChest: access restrictions.

## Appendix B — Rejected brain-MRI dataset

`kaggle simongraves/brain-mri-dataset` is a one-patient vendor sample from Unidata: 350 DICOM slices, a catalogue CSV and an example report. It fails rule 2 and is archived in `data/archive/` (deletable).

The wider MRI literature reports 95–99% accuracy, but those figures are inflated by duplicate images and patient leakage across splits (e.g. Yagis 2021, https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/). This is a useful general lesson for our patient-level splits.
