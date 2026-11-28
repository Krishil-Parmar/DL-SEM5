# prompts/

Versioned LLM prompts for the tuner arms (spec in docs/05):

| File | Used by |
|---|---|
| `tuner_system_v1.md` | A1, A2, A4: the static system prompt (task, fixed settings, search space, rules, output schema) |
| `prior_only_v1.md` | A0: propose 11 configs up front, without seeing any results |
| `coach_v1.md` | A3: bounded in-trial actions every 2 epochs |

Rules:
- Pilot the prompts on validation data only, then **freeze them in docs/07**. After that, never edit a file. A change means a new `_v2` file, a rerun of the affected runs and an amendment in docs/07.
- Prompts contain only task descriptions, settings and metrics. **Never put any CheXpert data in a prompt.**
- The prompts are committed to git; the tuning diaries in `outputs/tuning/` show what the LLM decided and why.
