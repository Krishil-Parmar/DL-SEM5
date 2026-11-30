# prompts/

Versioned LLM prompts for the tuner arms:

| File | Used by |
|---|---|
| `tuner_system_v1.md` | A2 (LLM tuner, all trials 2–12), A3 (same tuner plus the coach) and A5 (LLM proposes trials 2–4, then TPE): the static system prompt (task, fixed settings, search space, rules, output schema) |
| `coach_v1.md` | A3: bounded in-trial actions after epochs 2 and 4 |

Rules:
- The prompts were piloted on validation data only and then frozen before the official runs. They are never edited: a change would mean a new `_v2` file and a rerun of the affected runs.
- Prompts contain only task descriptions, settings and metrics. **Never put any CheXpert data in a prompt.**
- The prompts are committed to git; the tuning diaries in `outputs/tuning/` show what the LLM decided and why.
