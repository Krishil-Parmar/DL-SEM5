# 05 — LLM tuner specification (arms A0–A4)

## Privacy by design
The LLM **only ever receives metrics and hyperparameters**. It never sees images, reports, patient IDs, file paths or any CheXpert data. That keeps us inside the dataset's no-redistribution terms. Don't break this: no sample predictions, no image statistics beyond aggregate metrics.

## What the LLM sees (A1, A2, A4): one call before each trial (11 calls per run, since trial 1 is the default)

1. **System prompt** (static, cached; `prompts/tuner_system_v1.md`):
   - The task: "multi-label chest X-ray CNN, 5 pathologies, metric = mean AUROC, trained from scratch at 128 px".
   - The fixed settings and the search space (`src.search_space.describe_space()`).
   - The rules:
     - stay within the bounds;
     - aim for generalisation, not the validation score alone;
     - watch the train–val gap.
   - The output schema.
2. **History** (compact; this goes in the user message). One row per finished trial:
   - the config;
   - val mean AUROC and per-task val AUROC (rounded to 3 decimals);
   - for each epoch, train loss, val loss and val mean AUROC (a 6-point summary);
   - the train−val loss gap at the final epoch;
   - remaining trials.
   For A4, the validation numbers are the **Thresholdout outputs** and the guarded curves are never shown.
3. **Output.** Use structured outputs (a JSON schema), not free text:
   ```json
   {"config": {"lr": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "label_smoothing": 0.05,
               "aug_strength": 0.5, "uncertainty_policy": "ones"},
    "diagnosis": "≤40 words: what the curves show (e.g. overfitting after epoch 3)",
    "rationale": "≤40 words: why this config should generalise better"}
   ```
   - Pass the config through `src.search_space.validate_config`, and log any repairs.
   - Save the diagnosis and rationale to the **tuning diary** (`outputs/tuning/<arm>/run<k>/diary.jsonl`). They become slide material.

## A0 (prior-only control)
- **One call per run:** the same system prompt with **no history**. It returns a list of 11 configs (trials 2–12).
- Those configs run in order with no further LLM calls.
- If A2 does no better than A0, the gain came from prior knowledge, not from reading curves.

## A3 (coach, exploratory)
- Every `COACH_INTERVAL` = 2 epochs inside a trial, a short call goes out with that trial's epoch telemetry. It returns one bounded action from `src.search_space.COACH_ACTIONS`.
- Epochs discarded by a rollback still count toward the 6-epoch trial budget.
- The selected "config" for A3 is the trajectory, so its fresh-seed retrain replays the logged actions.

## API settings (verified 2026-11-28; recheck the docs if anything changes)

| | Haiku 5.5 | Opus 5.5 |
|---|---|---|
| Model ID | `claude-haiku-5-5` | `claude-opus-5-5` |
| Price ($/MTok, in/out) | 0.10 / 0.50 | 4 / 20 |
| Thinking | Default on; set effort `"low"` | **Cannot be disabled.** Use `output_config.effort = "low"` |
| `max_tokens` | 2,000 | 4,000 (includes thinking; caps worst-case cost) |

- **Structured outputs:** use `output_config.format`. Forced `tool_choice` returns a 400 error on Opus 5.5, and assistant prefill is not supported.
- **Removed parameters:** don't send `temperature`, `top_p` or `top_k`.
- **Prompt caching:** cache the static system prompt.
- **Batch API:** not used here, because the loop is sequential.
- **Cost logging:** every call goes through `src.budget.CostTracker`:
  - before the call, run `check_before(worst-case estimate)`;
  - after the call, run `add(...)` with the real `usage` fields.
  The **US$30 cap is hard**.
- **Failures:** handle `stop_reason` values `refusal` and `max_tokens`. If a call fails twice, fall back to repeating the incumbent config and log the fallback. Don't retry endlessly.
- **SDK usage:** if you are Claude Code, load the `claude-api` skill before writing any API code, and never guess SDK signatures.

## Prompt rules
- **Freeze the prompts before any audit result.**
  - Prompt files are versioned: `prompts/tuner_system_v1.md`, `prompts/prior_only_v1.md`, `prompts/coach_v1.md`.
  - Pilot on a single run, using validation only.
  - Freeze them in docs/07, then make no edits. A changed prompt means a new version, and every run is redone with it.
- **Same knowledge for every arm.** The system prompt may say it is a chest X-ray multi-label task, but it gives the LLM no information that the conventional tuners lack. Conventional tuners get the same bounds and the same default.
