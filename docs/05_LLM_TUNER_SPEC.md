# 05 — LLM tuner specification (arm A2_llm_tuner)

Implemented in `src/tuners.py` (`LLMTuner`), `src/llm_client.py` and `prompts/tuner_system_v1.md`. Self-test: `python -m src.tuners`, which uses a mocked client and makes no API spend. Exploratory arms A0, A1, A3 and A4 were cut for the deadline (D19). They are described at the bottom for reference only.

## Model and provider (D20)
| | |
|---|---|
| Model | **Claude Sonnet 4.6** via **Amazon Bedrock**, AU geo inference profile `au.anthropic.claude-sonnet-4-6`. Requests are processed in Australia |
| Client | `anthropic.AnthropicBedrock` (Bedrock runtime) in region `ap-southeast-2`. The Mantle client returned 404 for `au.*` ids |
| Credentials | **Local:** `AWS_PROFILE=VELM`.<br>**Colab:** `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (plus `AWS_SESSION_TOKEN` for temporary credentials) from Colab Secrets.<br>Never printed or committed |
| Why not Opus | The team's accounts have no Bedrock quota for Opus. The `unibucks` account has zero quota for every model, and VELM has quota only for Sonnet 4.6 (6M tokens and 50 requests per minute). The team asked for a Claude 4-series model |
| Price (assumed) | $3.30 / $16.50 per million tokens. That is first-party $3 / $15 plus about 10% for a Bedrock geo profile. Cache read $0.33, cache write 1.25× input |
| Settings (frozen) | `thinking={"type": "adaptive"}`, `output_config.effort="medium"`, `max_tokens=6000` (includes thinking). The system prompt is cached (`cache_control`). Structured output uses `OUTPUT_SCHEMA`. No temperature, top_p or top_k |

**Official runs (docs/07 amendment 2, D24):** the **Anthropic API**, `claude-sonnet-4-6` with `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. It is the same model with the same settings. Bedrock stays only as an all-or-nothing fallback.

## Privacy by design
The LLM **only ever receives hyperparameters and aggregate metrics**: no images, paths, patient IDs, seeds, devices or timings. It also gets nothing from the audit or official_valid splits. A whitelist in `history_for_llm()` enforces this, and the self-test checks it. Bedrock does not store or train on prompts.

## One call before each of trials 2–N
Trial 1 is `DEFAULT_CONFIG` and needs no call, so a 12-trial run makes 11 calls.

1. **System prompt** (`prompts/tuner_system_v1.md`; `{{SEARCH_SPACE}}` is filled in from `describe_space()`):
   - the task, the fixed training settings and the scoring and selection rule;
   - the meaning of each hyperparameter and each metric;
   - generic tuning advice: diagnose under- and over-fitting, balance exploring against exploiting, treat tiny differences with caution, don't repeat configs, stay within bounds.

   It contains **no** results from the C1/C2 runs or the pilot.
2. **User message**: compact, sorted JSON produced by `build_user_message()`. It contains `trials_total`, `trials_finished`, `next_trial`, `trials_remaining_including_next`, `best_so_far`, and per finished trial:
   - `config`;
   - `curve`: for each epoch, `[epoch, train_loss, val_loss, val_mean_auroc]`;
   - `final`: `val_mean_auroc`, per-finding `val_auroc`, `train_eval_mean_auroc`, `gap_auroc` and `gap_loss`.
3. **Output** (structured, JSON schema): `{"config": {six hyperparameters}, "diagnosis": "...", "rationale": "..."}`.
   - The config goes through `validate_config`, so out-of-range values are clipped and logged as `config_issues`.
   - The diagnosis and rationale go to `outputs/tuning/A2_llm_tuner/run<K>/diary.jsonl` and become slide material.

## Persistence and resume (protocol requirement)
- **Persist before training.** Each proposal is written to `run<K>/proposalNN.json` before its trial trains. The file holds: the config, the raw config, the raw text, a thinking summary, usage, cost, model, settings, prompt version and sha256, and the sha256 of the exact user message (`history_digest`).
- **Replay on resume.** `run_tuner.py` reloads the finished `trialNN.json` files. `ask()` then replays any persisted proposal and **never re-calls the API** for it, so a resumed run continues exactly where it stopped.
- **History check.** If a persisted proposal's `history_digest` doesn't match the current history, the tuner raises an error instead of replaying or re-proposing silently.

## Failures
- **Refusal, `max_tokens` or invalid JSON:** retry once. If that also fails, fall back to the **incumbent** config (the best so far) and record `source = "fallback_incumbent"` with both attempts.
- **API or transport errors** (after the SDK's 4 retries), **and `BudgetExceeded`:** the error is raised and the run stops. Rerunning the launcher resumes from the last finished trial. This counts as a stoppage, not a tuning decision.

## Cost control
- Every call goes through `src.budget.CostTracker`. `check_before` uses a worst case: input estimated as characters/3, output as `max_tokens`. `add` then records the real usage.
- Each process writes its own CSV in `outputs/logs/api_costs/`. Every check re-sums **all** those CSVs, so 3 parallel Colab runs share the single **US$15 hard cap**.
- **Measured** in the smoke test: $0.016 for the first call. Expected total: about $0.02–0.06 per call × 66 official calls ≈ $2–4.

## Prompt rules
- **Freeze.** Pilot on validation only (tag `pilot_a2`, never reported), then freeze the prompt file, its sha256, the model id and the settings in docs/07. After the freeze, any change means a new version, rerunning every run and an amendment in docs/07.
- **No extra knowledge.** The LLM gets nothing the conventional tuners lack beyond the plain-language task description. It sees the same bounds, the same default, the same trials and the same epochs.

---

### Exploratory arms (docs/07 amendment 1, D23)
- **A5_llm_tpe_hybrid** (`src.tuners.HybridTuner`):
  - Trial 1 is the default. Trials 2–4 come from the LLM, with the A2 prompt and settings plus the `HYBRID_NOTE` line: "you choose only trials 2–4; TPE then uses all results".
  - Trials 5–12 come from TPE (`make_tpe_sampler(seed)`), rebuilt from every finished trial. That is a pure function of the history, recorded with `source = "tpe"` and no API call.
- **A3_llm_coach** (`src.tuners.LLMCoach` plus the `coach=` hook in `src.train.train_trial`):
  - Between trials it behaves exactly like A2. Inside each trial, after epochs 2 and 4, one call with `prompts/coach_v1.md` (effort `low`, `max_tokens` 2000) returns one bounded action.
  - Each decision is saved to `run<K>/coach/trialNN_epE.json` with a digest of the exact message, and replayed if the same situation recurs on resume.
  - The coach sees only this trial's config, its current settings, the per-epoch curve and the latest per-finding validation AUROC.
  - Cost so far: about $0.0035 per coach call.

### Still cut (D19); reference only
- **A0 (prior-only):** one call per run, no history, 11 configs up front.
- **A1 (cheap tier):** the A2 protocol on a smaller model.
- **A4 (Thresholdout):** `val_guarded` visible only through `src/thresholdout.py`.
