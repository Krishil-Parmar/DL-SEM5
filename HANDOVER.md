# HANDOVER: Phase 3 (LLM tuner arms) → Aarav

_Written 2026-11-29, about 21:30 AEDT, by Krishil's Claude Code session. Branch **`phase3-llm-tuner`** (pushed). Presentation: **2026-11-30**._

> **For Claude Code:** read `AGENTS.md` (the rules) first, then this file, then `docs/STATUS.md`. Everything below is verified unless marked otherwise. **Do not change anything that docs/07 freezes.**

> **UPDATE 2026-11-30 (Aarav's Claude Code session): §4 and §5 are DONE. Everything is now on `main`, and the branches named below were merged and deleted.** All 30 official runs completed on a Colab L4, and the audit was unsealed once at about 07:59 AEDT. The outputs are merged into the repo and `notebooks/main.ipynb` re-runs top to bottom. Result: A2 0.7632 vs C2 0.7616 audit AUROC, +0.0016 (CI +0.0005 to +0.0024), 5/6 wins, Wilcoxon p = 0.0625. That means "**did not clearly beat**". Spend: $2.78. See the `docs/STATUS.md` log. What's left: slides (docs/06) and a PR to main when the team is ready.

---

## 1. Where things stand (60 seconds)

- **Done**
  - Phases 0–2 (Aarav): C1 random search and C2 TPE, 6 runs × 12 trials each on an L4. They are almost tied on validation: 0.7510 vs 0.7516.
  - Phase 3 code (Krishil): the LLM tuner (A2), plus two exploratory arms:
    - A5: the LLM picks trials 2–4, then TPE takes over;
    - A3: an in-run coach.
  - Mocked tests and real smoke tests pass.
  - Pilot on validation only, never reported: 4 trials, 3 clean LLM calls.
  - **Protocol frozen** in docs/07, with amendments 1 and 2. **No audit number has been seen.**
- **Not done**
  1. The official LLM runs on a Colab **L4**: A2 × 6 first, then A5 × 6 and A3 × 6. About 4 h in total; A2 finishes in about 1.3 h.
  2. **Unsealing, once**, then notebook §7–12 and the slides.
- **Spend so far:** **$0.14** of the **US$15** cap. That was smoke tests and the pilot on Bedrock, all logged in `outputs/logs/api_costs/*.csv`.
- **Provider for the official runs** (amendment 2): **your Anthropic API key**, model `claude-sonnet-4-6`, `LLM_PROVIDER=anthropic`. This is the same model as the Bedrock pilot. No code change is needed.

## 2. Commit map (branch `phase3-llm-tuner`)

| Commit | What |
|---|---|
| `b569b77` | **Frozen A2 code and prompt.** The launcher runs A2 from exactly this commit |
| `908db31` | docs/07 FROZEN |
| `bbbf565` | Pilot outputs (`outputs/tuning/pilot_a2`; never reported) |
| `af6a01c` | Amendment-1 code: A5 hybrid and A3 coach. The coach hook is bit-identical for every other arm (checked) |
| `76fa60a` | docs/07 amendment 1 (exploratory arms) |
| `b6578ac` | Launcher: works with the VS Code Colab extension; L4 confirmed |
| latest | Amendment 2 (Anthropic API), the launcher's provider switch, this file |

## 3. One-time setup on your Mac

```bash
git fetch origin && git switch phase3-llm-tuner          # or: git switch -c phase3-llm-tuner --track origin/phase3-llm-tuner
pip install -r requirements.txt                          # anthropic[bedrock], optuna, ...
# REQUIRED: notebook outputs embed CheXpert X-rays and must never reach git (the repo is PUBLIC)
pip install nbstripout && nbstripout --install && git config filter.nbstripout.required true
# Local LLM config (.env is git-ignored). Never commit it and never print the key.
printf 'LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=<your key>\n' > .env
# Self-tests (no API spend)
for m in labels search_space thresholdout budget tuners; do python -m src.$m; done
python scripts/unseal_and_evaluate.py --self-test        # synthetic data only; opens no sealed file
# Data check (your caches are in data/ on this Mac): raises if the cache doesn't match the manifest sha
python -c "from src.data import load_bundle; b = load_bundle(64, 'cpu'); print({k: len(v) for k, v in b.splits.items()})"
```

**Smoke test of your API key** (one real call, about $0.02):

```bash
python scripts/run_tuner.py --arm A2_llm_tuner --run 0 --trials 2 --epochs 1 --limit-train 512 --tag _smoke_api --device mps
rm -rf outputs/tuning/_smoke_api        # keep outputs/logs/api_costs/smoke_api_*.csv: the cap counts it
```

Expect trial 2 to print an `LLM [llm] diagnosis: ...` line. The proposal file should show `"model": "claude-sonnet-4-6"`.

## 4. The official runs (the main job)

- **GPU: NVIDIA L4 only.** This is frozen, because C1 and C2 ran all 144 trials on an L4. The launcher **refuses** any other GPU.
- **PyTorch:** C1/C2 used torch 2.14.1+cu130. The launcher prints a warning if Colab's version differs; note that in STATUS as a limitation.

1. **Open `scripts/colab_runner.ipynb` from the branch head:**
   - **Browser:** `https://colab.research.google.com/github/Krishil-Parmar/DL-SEM5/blob/phase3-llm-tuner/scripts/colab_runner.ipynb`, then Runtime → Change runtime type → **L4**.
   - **VS Code** (Colab extension 0.9.7): Select Kernel → Colab → New Colab Server → **L4**.
2. **In section 2 of the launcher:**
   - `LLM_PROVIDER = "anthropic"` is the default. Leave it.
   - `USE_COLAB_SECRETS = True` in the **browser**: add the secret `ANTHROPIC_API_KEY` (key icon) with notebook access ON.
   - `USE_COLAB_SECRETS = False` in **VS Code**: Colab Secrets don't exist there. A hidden prompt asks for the key instead.
3. **Run all.** It will:
   - mount Drive (`MyDrive/DL-SEM5`);
   - clone the repo and check out **`b569b77` for A2** and **`af6a01c` for A5 and A3**;
   - copy the committed cost logs to Drive, so the cap counts the earlier spend;
   - run the mocked self-test and **one real LLM check** ("credentials work");
   - then queue **all 6 A2 runs first**, followed by A5 and A3 interleaved by run, 3 processes at a time.

   Results go to `MyDrive/DL-SEM5/repo/outputs`.
4. **If it disconnects or crashes:** Run all again. Finished trials are skipped. Each LLM proposal was saved **before** its trial trained and is replayed, never paid for twice. Coach decisions are replayed too, or asked again only if their trial restarted.
5. **Expected cost:** about $3–5 in total. The cap is enforced across all parallel processes, and the run stops with `BudgetExceeded` before it can go over.

**If time runs short:** A2 6/6 is enough for the headline. Each exploratory arm is analysed only if it has **at least 3 complete runs** at unseal time. That rule was set in amendment 1, before any results.

## 5. Unseal (ONCE), then finish

1. When the summary in section 6 shows **A2 at 6/6 runs with 12/12 trials each**, plus whatever A5 and A3 finished, set `UNSEAL_NOW = True` in launcher **section 8** and run it **once**. `scripts/unseal_and_evaluate.py` refuses to run if docs/07 isn't frozen or any core run is incomplete. It writes:
   - `outputs/tables/headline.csv`
   - `outputs/tables/e2_{runs,arms,tests,anytime}.csv`
   - `outputs/figures/e2_{audit_auroc,anytime,optimism}.png`
2. On the Mac, run `scripts/sync_drive.sh pull`, then re-run `notebooks/main.ipynb` **top to bottom**.
   - §7–12 load the new files.
   - §12 **generates the headline sentence** from `headline.csv`: "better" only if the 95% CI excludes 0 **and** the Wilcoxon p < 0.05; otherwise "matched / did not clearly beat" (docs/06 §2).
3. Tick "Audit predictions unsealed — date" in docs/07. Build the slides from `outputs/figures` and `outputs/tables` (docs/06, including slide 12b for the exploratory arms).
4. Update `docs/STATUS.md` and this file. Commit (metrics only: `sealed/`, `data/` and `.env` are git-ignored), push, then open a PR to `main` when the team is ready.

## 6. Rules that must not be broken (details in AGENTS.md and docs/07)

- **Never look at the audit or official_valid results before step 5.1**, and never choose anything by them.
- **Don't edit** `prompts/*.md`, `src/tuners.py`, `src/train.py`, `src/search_space.py` or `src/llm_client.py` before the runs finish. The launcher pins the code commits anyway; any change would need a docs/07 amendment.
- **L4 only, and one LLM provider for every official LLM run.**
- **The headline is the pre-registered A2 vs C2 test.** A5 and A3 are exploratory and Holm-corrected; they cannot change the headline wording. Never claim "proves" or "many-fold".
- **The LLM only ever sees hyperparameters and aggregate metrics**, never images, paths, patients or audit data. The whitelist is in `src/tuners.history_for_llm` and `build_coach_message`.
- **No data in git.** Keep the nbstripout filter required, and never commit `data/`, `sealed/` or `.env`.

## 7. Gotchas we already hit

- **Data folder:** CheXpert caches copied into a folder **outside** `data/` (e.g. Finder's `data copy/`) are NOT git-ignored. Keep them in `data/`.
- **nbstripout:** the `.gitattributes` filter does nothing in a clone where it isn't installed. That is why section 3 sets it to `required`.
- **Sleep:** a sleeping Mac stops local runs (the pilot lost hours). VS Code Colab also needs the Mac awake, plugged in, and with the lid open.
- **Bedrock accounts:** the `unibucks` AWS account has 0 Bedrock quota, and VELM only has Sonnet 4.6. That is why the model is Sonnet 4.6, not Opus (D20). A VELM quota request for L4 EC2 instances is **pending**; it isn't needed if Colab works.
- **Duplicate-check cell:** the notebook's §3 duplicate cell uses `data/interim/duplicate_pairs.csv` when present, which it is on your Mac, and falls back to the committed summary otherwise.
- **Signal is tiny:** tuner differences on validation are about 0.0005, with GPU noise about 0.001–0.002. Expect a "similar" headline. That is a valid, pre-registered outcome.

## 8. Where things are

| What | Where |
|---|---|
| LLM tuner, hybrid, coach | `src/tuners.py` (`LLMTuner`, `HybridTuner`, `LLMCoach`); hook in `src/train.py` (`coach=`) |
| Provider and client | `src/llm_client.py` (`LLM_PROVIDER`: `anthropic` or `bedrock`) |
| Cost cap | `src/budget.py` (`CostTracker`, US$15 from `src/config.py`); logs in `outputs/logs/api_costs/` |
| Prompts | `prompts/tuner_system_v1.md` (A2, A5), `prompts/coach_v1.md` (A3) |
| Launcher | `scripts/colab_runner.ipynb` (§2 settings, §5 queue, §6 summary, §8 unseal) |
| Evaluation | `scripts/unseal_and_evaluate.py` |
| Protocol and decisions | `docs/07_PREREGISTRATION.md` (frozen + amendments 1–2), `docs/02_DECISIONS.md` (D20–D24) |
| Tuning diaries (slide material) | `outputs/tuning/<arm>/run<K>/diary.jsonl`, `.../coach_diary.jsonl` |

**Suggested first message to Claude Code:**
> "Read AGENTS.md and HANDOVER.md, then do HANDOVER §3: setup, self-tests and the API smoke test. Then help me launch §4 on a Colab L4 and stop before §5 until all A2 runs are complete."
