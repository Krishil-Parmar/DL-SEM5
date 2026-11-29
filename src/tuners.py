"""Tuner interface + the two conventional tuners (C1 random search, C2 Optuna TPE).

A tuner proposes the next config from the finished-trial history; the training loop (scripts/run_tuner.py) never
changes when a new tuner is added. `history` is the list of finished trial dicts as returned by
`src.train.train_trial` (each has at least "config" and "score"; "per_epoch" holds the training curves).

The LLM tuner (arm A2_llm_tuner, `LLMTuner` below, docs/05) starts from DEFAULT_CONFIG as trial 1 and stays inside
SEARCH_SPACE like every other arm.

Resume: `ask(history)` is a pure function of (seed, history): rebuilding a tuner from the finished trials and
asking again continues the same sequence an uninterrupted run would have produced. The LLM is not deterministic,
so LLMTuner persists every proposal (config + raw response) BEFORE the trial trains, and replays it on resume.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from src.search_space import DEFAULT_CONFIG, SEARCH_SPACE, Choice, Float, Int, describe_space, make_tpe_sampler, \
    sample_random, suggest_optuna, validate_config


class Tuner:
    """Proposes configs. `ask` returns the config for trial len(history)+1; `tell` reports its score."""

    def ask(self, history: list[dict]) -> dict:
        raise NotImplementedError

    def tell(self, config: dict, score: float) -> None:
        pass


class RandomTuner(Tuner):
    """C1: trial 1 = DEFAULT_CONFIG, then `sample_random(random.Random(seed))` draws in a fixed order."""

    def __init__(self, seed: int):
        self.seed = seed
        self._rng = random.Random(seed)
        self._configs: list[dict] = [dict(DEFAULT_CONFIG)]

    def ask(self, history: list[dict]) -> dict:
        n = len(history)
        while len(self._configs) <= n:  # lazily extend; replays the draws of already-finished trials on resume
            self._configs.append(sample_random(self._rng))
        return dict(self._configs[n])


def _distributions() -> dict:
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    out = {}
    for key, spec in SEARCH_SPACE.items():
        if isinstance(spec, Choice):
            out[key] = CategoricalDistribution(list(spec.options))
        elif isinstance(spec, Int):
            out[key] = IntDistribution(spec.low, spec.high)
        else:
            out[key] = FloatDistribution(spec.low, spec.high, log=spec.log)
    return out


def _same(a: dict, b: dict) -> bool:
    for k in SEARCH_SPACE:
        x, y = a.get(k), b.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
                return False
        elif x != y:
            return False
    return True


class TPETuner(Tuner):
    """C2: Optuna TPE (make_tpe_sampler), direction maximize, DEFAULT_CONFIG enqueued as trial 1."""

    def __init__(self, seed: int):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self.seed = seed
        self._study = None
        self._pending = None  # (optuna trial, config) between ask and tell
        self._n_told = 0

    def _new_study(self):
        study = self._optuna.create_study(direction="maximize", sampler=make_tpe_sampler(self.seed))
        study.enqueue_trial(dict(DEFAULT_CONFIG))
        return study

    def _tell_value(self, study, trial, score):
        if score is None or (isinstance(score, float) and math.isnan(score)):
            study.tell(trial, state=self._optuna.trial.TrialState.FAIL)
        else:
            study.tell(trial, float(score))

    def _rebuild(self, history: list[dict]):
        """Rebuild the study from finished trials. First choice: replay ask/tell, which reproduces the sampler's RNG
        stream exactly (resume == uninterrupted run). If the replayed suggestions differ from the recorded configs
        (e.g. another optuna version), fall back to inserting the finished trials with create_trial/add_trial."""
        study = self._new_study()
        ok = True
        for h in history:
            trial = study.ask()
            if not _same(suggest_optuna(trial), h["config"]):
                ok = False
                break
            self._tell_value(study, trial, h["score"])
        if ok:
            return study
        study = self._optuna.create_study(direction="maximize", sampler=make_tpe_sampler(self.seed))
        dists = _distributions()
        for h in history:
            params = {k: h["config"][k] for k in SEARCH_SPACE}
            score = h["score"]
            if score is None or (isinstance(score, float) and math.isnan(score)):
                t = self._optuna.trial.create_trial(params=params, distributions=dists,
                                                    state=self._optuna.trial.TrialState.FAIL)
            else:
                t = self._optuna.trial.create_trial(params=params, distributions=dists, value=float(score))
            study.add_trial(t)
        return study

    def ask(self, history: list[dict]) -> dict:
        if self._study is None or self._n_told != len(history):
            self._study = self._rebuild(history) if history else self._new_study()
            self._n_told = len(history)
            self._pending = None
        if self._pending is None:
            trial = self._study.ask()
            self._pending = (trial, suggest_optuna(trial))
        return dict(self._pending[1])

    def tell(self, config: dict, score: float) -> None:
        if self._pending is None:
            raise RuntimeError("tell() called before ask()")
        trial, _ = self._pending
        self._tell_value(self._study, trial, score)
        self._pending = None
        self._n_told += 1


# ---------------------------------------------------------------------------------------------------------------
# A2: the LLM tuner (docs/05). The LLM sees ONLY hyperparameters + aggregate train/validation metrics.
# ---------------------------------------------------------------------------------------------------------------
LLM_ARM = "A2_llm_tuner"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "tuner_system_v1.md"
# Frozen in docs/07. Sonnet 4.6: adaptive thinking (must be set explicitly) + effort; max_tokens covers thinking.
LLM_SETTINGS = {"thinking": "adaptive", "effort": "medium", "max_tokens": 6000}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "config": {
            "type": "object",
            "properties": {
                "lr": {"type": "number"},
                "weight_decay": {"type": "number"},
                "dropout": {"type": "number"},
                "label_smoothing": {"type": "number"},
                "aug_strength": {"type": "number"},
                "uncertainty_policy": {"type": "string", "enum": ["zeros", "ones", "ignore"]},
            },
            "required": ["lr", "weight_decay", "dropout", "label_smoothing", "aug_strength", "uncertainty_policy"],
            "additionalProperties": False,
        },
        "diagnosis": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["config", "diagnosis", "rationale"],
    "additionalProperties": False,
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def render_system_prompt(path: Path = PROMPT_PATH) -> str:
    """The frozen prompt file with the search space filled in from src/search_space.py (so they cannot drift)."""
    return Path(path).read_text().replace("{{SEARCH_SPACE}}", describe_space())


def _r(x, nd: int = 4):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def history_for_llm(history: list[dict]) -> list[dict]:
    """WHITELIST of what the LLM may see per finished trial: config + aggregate train/val metrics.
    Never: seeds, paths, devices, timings, sealed/audit/official predictions or any data."""
    out = []
    for i, h in enumerate(history, 1):
        pe = h.get("per_epoch") or []
        last = pe[-1] if pe else {}
        out.append({
            "trial": i,
            "config": {k: (_r(v, 6) if isinstance(v, float) else v) for k, v in h["config"].items() if k in SEARCH_SPACE},
            "curve": [[int(e["epoch"]), _r(e.get("train_loss")), _r(e.get("val_loss")), _r(e.get("val_mean_auroc"))]
                      for e in pe],
            "final": {
                "val_mean_auroc": _r(h.get("score")),
                "val_auroc": {str(t): _r(v) for t, v in (h.get("final_val_auroc") or {}).items()},
                "train_eval_mean_auroc": _r(last.get("train_eval_mean_auroc")),
                "gap_auroc": _r(last.get("gap_auroc")),
                "gap_loss": _r(last.get("gap_loss")),
            },
        })
    return out


def build_user_message(history: list[dict], trial: int, n_trials: int, note: str = "") -> str:
    hist = history_for_llm(history)
    scored = [(h["final"]["val_mean_auroc"], -h["trial"]) for h in hist if h["final"]["val_mean_auroc"] is not None]
    best = max(scored) if scored else None
    payload = {
        "trials_total": n_trials,
        "trials_finished": len(hist),
        "next_trial": trial,
        "trials_remaining_including_next": n_trials - trial + 1,
        "best_so_far": None if best is None else {"trial": -best[1], "val_mean_auroc": best[0]},
        "history": hist,
    }
    return ("Results so far (JSON):\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"))
            + f"\n\nPropose the configuration for trial {trial} of {n_trials}." + (f"\n{note}" if note else ""))


def incumbent_config(history: list[dict]) -> dict:
    """Best finished config so far (ties -> earliest); DEFAULT_CONFIG if nothing scored."""
    best, best_score = None, -math.inf
    for h in history:
        s = h.get("score")
        if s is not None and math.isfinite(s) and s > best_score:
            best, best_score = h["config"], s
    return dict(best if best is not None else DEFAULT_CONFIG)


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _parse_response(resp) -> tuple[dict | None, str | None, str, str]:
    """(parsed JSON or None, error or None, raw text, thinking summary)."""
    blocks = list(getattr(resp, "content", []) or [])
    text = next((b.text for b in blocks if getattr(b, "type", None) == "text"), "")
    thinking = "\n".join((getattr(b, "thinking", "") or "") for b in blocks if getattr(b, "type", None) == "thinking")
    stop = getattr(resp, "stop_reason", None)
    if stop in ("refusal", "max_tokens"):
        return None, f"stop_reason={stop}", text, thinking
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json", text, thinking
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
        return None, "missing_config", text, thinking
    return data, None, text, thinking


class LLMTuner(Tuner):
    """A2: before each trial t >= 2, one LLM call proposes the config from the finished-trial history (docs/05).

    Trial 1 = DEFAULT_CONFIG (no call). Each proposal is written to `out_dir/proposalNN.json` BEFORE training and
    replayed on resume (no new API call); a replayed proposal must match the history it was made from (digest).
    Failures: refusal / max_tokens / unparsable JSON -> one retry, then fall back to the incumbent config (logged).
    API/transport errors and BudgetExceeded are raised: the run stops and resumes later from the finished trials.
    """

    def __init__(self, seed: int, out_dir, *, n_trials: int | None = None, client=None, model: str | None = None,
                 tracker=None, cost_log_name: str | None = None, prompt_path: Path = PROMPT_PATH,
                 settings: dict | None = None, arm: str = LLM_ARM, note: str = ""):
        from src.config import TRIALS_PER_RUN

        self.seed = seed
        self.arm = arm
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n_trials = int(n_trials or TRIALS_PER_RUN)
        self._client = client
        self.model = model
        self._tracker = tracker
        self.cost_log_name = cost_log_name or f"{arm}_run{seed}"
        self.system_prompt = render_system_prompt(prompt_path)
        self.prompt_version = Path(prompt_path).stem
        self.prompt_sha256 = _sha256(self.system_prompt)
        self.settings = {**LLM_SETTINGS, **(settings or {})}
        self.note = note                     # extra line in the user message (hybrid arm only; '' for A2/A3)
        self.n_api_calls = 0
        self.last_record: dict | None = None

    # -- plumbing -------------------------------------------------------------------------------------------------
    def _client_and_model(self):
        from src.llm_client import make_client, model_id

        if self.model is None:
            self.model = model_id()
        if self._client is None:
            self._client = make_client()
        return self._client, self.model

    @property
    def tracker(self):
        if self._tracker is None:
            from src.budget import CostTracker
            from src.config import API_BUDGET_USD, PATHS

            d = PATHS.logs / "api_costs"
            self._tracker = CostTracker(API_BUDGET_USD, d / f"{self.cost_log_name}.csv", shared_glob=str(d / "*.csv"))
        return self._tracker

    def _proposal_path(self, t: int) -> Path:
        return self.out_dir / f"proposal{t:02d}.json"

    def _ensure_diary(self, rec: dict) -> None:
        path = self.out_dir / "diary.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    done.add(json.loads(line)["trial"])
                except (json.JSONDecodeError, KeyError):
                    pass
        if rec["trial"] in done:
            return
        entry = {k: rec.get(k) for k in ("trial", "source", "config", "diagnosis", "rationale", "model",
                                         "prompt_version", "created_at")}
        with path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def _call(self, user: str, tag: str):
        from src.budget import estimate_usd

        client, model = self._client_and_model()
        est_in = (len(self.system_prompt) + len(user)) // 3 + 100          # chars/3 over-estimates tokens
        self.tracker.check_before(estimate_usd(model, est_in, self.settings["max_tokens"]))   # worst case
        resp = client.messages.create(
            model=model,
            max_tokens=self.settings["max_tokens"],
            system=[{"type": "text", "text": self.system_prompt, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            thinking={"type": self.settings["thinking"]},
            output_config={"effort": self.settings["effort"],
                           "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        self.n_api_calls += 1
        u = resp.usage
        usd = self.tracker.add(model, int(u.input_tokens), int(u.output_tokens),
                               int(getattr(u, "cache_read_input_tokens", 0) or 0),
                               int(getattr(u, "cache_creation_input_tokens", 0) or 0), tag=tag)
        usage = {"input_tokens": int(u.input_tokens), "output_tokens": int(u.output_tokens),
                 "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
                 "cache_creation_input_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0)}
        return resp, usage, usd

    def _base_record(self, t: int, source: str, config: dict, digest: str | None) -> dict:
        return {"arm": self.arm, "run": self.seed, "trial": t, "source": source, "config": config,
                "model": self.model, "settings": dict(self.settings), "prompt_version": self.prompt_version,
                "prompt_sha256": self.prompt_sha256, "history_digest": digest, "attempts": [],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # -- Tuner interface ----------------------------------------------------------------------------------------
    def ask(self, history: list[dict]) -> dict:
        t = len(history) + 1
        path = self._proposal_path(t)
        if path.exists():                                   # resume: replay, never re-call the API
            rec = json.loads(path.read_text())
            if t > 1 and rec.get("history_digest") != _sha256(build_user_message(history, t, self.n_trials, self.note)):
                raise RuntimeError(f"{path} was proposed from a different history than the finished trials now on "
                                   "disk; refusing to replay or re-propose silently. Stop and ask a human.")
            self._ensure_diary(rec)
            self.last_record = rec
            return dict(rec["config"])

        if t == 1:
            rec = self._base_record(t, "default", dict(DEFAULT_CONFIG), None)
        else:
            rec = self._propose(history, t)
        _write_json_atomic(path, rec)                       # persisted BEFORE the trial trains
        self._ensure_diary(rec)
        self.last_record = rec
        return dict(rec["config"])

    def _propose(self, history: list[dict], t: int) -> dict:
        user = build_user_message(history, t, self.n_trials, self.note)
        digest = _sha256(user)
        attempts = []
        for attempt in (1, 2):
            resp, usage, usd = self._call(user, tag=f"{self.arm}/run{self.seed}/trial{t:02d}/try{attempt}")
            data, err, text, thinking = _parse_response(resp)
            attempts.append({"attempt": attempt, "response_id": getattr(resp, "id", None),
                             "stop_reason": getattr(resp, "stop_reason", None), "error": err, "usage": usage,
                             "usd": round(usd, 6), "raw_text": text, "thinking_summary": thinking[:8000]})
            if data is not None:
                cfg, issues = validate_config(data["config"])
                rec = self._base_record(t, "llm", cfg, digest)
                rec.update(raw_config=data["config"], config_issues=issues,
                           diagnosis=str(data.get("diagnosis", ""))[:1000],
                           rationale=str(data.get("rationale", ""))[:1000], attempts=attempts)
                return rec
        rec = self._base_record(t, "fallback_incumbent", incumbent_config(history), digest)
        rec.update(config_issues=[], diagnosis="", attempts=attempts,
                   rationale="LLM failed twice (see attempts); repeating the incumbent config per docs/05.")
        return rec


# ---------------------------------------------------------------------------------------------------------------
# EXPLORATORY arms (docs/07 amendment 1): A5 hybrid (LLM warm start -> TPE) and A3 in-run coach.
# ---------------------------------------------------------------------------------------------------------------
HYBRID_ARM = "A5_llm_tpe_hybrid"
COACH_ARM = "A3_llm_coach"
HYBRID_N_LLM = 3          # trials 2..4 by the LLM (they replace C2's three random startup trials), 5..12 by TPE
HYBRID_NOTE = ("Role in this run: you choose only trials 2-4. A Bayesian optimiser (TPE) then uses ALL results to "
               "choose trials 5-12, so prefer informative, well-spread configurations that teach it the most.")


class HybridTuner(LLMTuner):
    """A5: identical to C2 (TPE, n_startup_trials=4, DEFAULT_CONFIG first) EXCEPT that TPE's random startup trials
    2-4 are replaced by LLM proposals. Trials 5-12: TPE rebuilt from every finished trial (pure function of history),
    recorded as proposals with source 'tpe' (no API call)."""

    def __init__(self, seed: int, out_dir, n_llm: int = HYBRID_N_LLM, **kwargs):
        kwargs.setdefault("arm", HYBRID_ARM)
        kwargs.setdefault("note", HYBRID_NOTE)
        super().__init__(seed, out_dir, **kwargs)
        self.n_llm = n_llm

    def _propose(self, history: list[dict], t: int) -> dict:
        if t <= 1 + self.n_llm:
            return super()._propose(history, t)
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=make_tpe_sampler(self.seed))
        dists = _distributions()
        for h in history:
            params = {k: h["config"][k] for k in SEARCH_SPACE}
            s = h.get("score")
            if s is None or (isinstance(s, float) and not math.isfinite(s)):
                tr = optuna.trial.create_trial(params=params, distributions=dists, state=optuna.trial.TrialState.FAIL)
            else:
                tr = optuna.trial.create_trial(params=params, distributions=dists, value=float(s))
            study.add_trial(tr)
        cfg = suggest_optuna(study.ask())
        rec = self._base_record(t, "tpe", cfg, _sha256(build_user_message(history, t, self.n_trials, self.note)))
        rec.update(config_issues=[], diagnosis="", rationale="TPE (Bayesian optimisation) proposal from all finished trials.")
        return rec


COACH_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "coach_v1.md"
COACH_SETTINGS = {"thinking": "adaptive", "effort": "low", "max_tokens": 2000}
COACH_SCHEMA = {
    "type": "object",
    "properties": {
        "lr_multiplier": {"type": "number", "enum": [0.5, 1, 2]},
        "weight_decay_multiplier": {"type": "number", "enum": [0.5, 1, 2]},
        "dropout_delta": {"type": "number", "enum": [-0.1, 0, 0.1]},
        "aug_delta": {"type": "number", "enum": [-0.2, 0, 0.2]},
        "control": {"type": "string", "enum": ["continue", "stop", "rollback_to_best"]},
        "reason": {"type": "string"},
    },
    "required": ["lr_multiplier", "weight_decay_multiplier", "dropout_delta", "aug_delta", "control", "reason"],
    "additionalProperties": False,
}
NOOP_ACTION = {"lr_multiplier": 1.0, "weight_decay_multiplier": 1.0, "dropout_delta": 0.0, "aug_delta": 0.0,
               "control": "continue"}


def validate_action(a: dict) -> tuple[dict, list[str]]:
    """Map an LLM coach answer onto COACH_ACTIONS; anything invalid becomes the no-op for that field (logged)."""
    from src.search_space import COACH_ACTIONS

    out, issues = {}, []
    for key, default in NOOP_ACTION.items():
        allowed = COACH_ACTIONS[key]
        v = a.get(key, default)
        if key == "control":
            ok = v in allowed
        else:
            try:
                v = float(v)
                ok = any(math.isclose(v, float(x), abs_tol=1e-9) for x in allowed)
            except (TypeError, ValueError):
                ok = False
        if not ok:
            issues.append(f"{key}={a.get(key)!r} invalid -> {default!r}")
            v = default
        out[key] = v
    return out, issues


def build_coach_message(ctx: dict, trial: int, earlier_best: float | None) -> str:
    """WHITELIST for the coach: this trial's config, current settings and per-epoch aggregate metrics only."""
    pe = ctx["per_epoch"]
    prev = [{k: r["coach_action"].get(k) for k in ("after_epoch", *NOOP_ACTION)} for r in pe if r.get("coach_action")]
    payload = {
        "trial": trial,
        "epochs_total": ctx["epochs"],
        "epochs_done": ctx["epoch"],
        "config": {k: (_r(v, 6) if isinstance(v, float) else v) for k, v in ctx["config"].items() if k in SEARCH_SPACE},
        "current_settings": {k: (_r(v, 6) if isinstance(v, float) else v) for k, v in ctx["state"].items()},
        "curve": [[int(r["epoch"]), _r(r.get("train_loss")), _r(r.get("val_loss")), _r(r.get("val_mean_auroc")),
                   _r(r.get("gap_auroc"))] for r in pe],
        "val_auroc_latest": {str(k): _r(v) for k, v in (pe[-1].get("val_auroc") or {}).items()},
        "previous_actions": prev,
        "best_epoch": int(ctx["best_epoch"]),
        "best_val_auroc_of_earlier_trials": earlier_best,
    }
    return ("Training run status (JSON):\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"))
            + f"\n\nChoose your action after epoch {ctx['epoch']} of {ctx['epochs']}.")


class LLMCoach:
    """A3: the in-run coach. `for_trial(t, history)` returns the callable passed to src.train.train_trial(coach=...).
    Each decision is persisted to out_dir/coach/trialNN_epE.json (with a digest of the exact message) and replayed if
    the same situation recurs on resume; a stale file (different telemetry after a restarted trial) is re-asked.
    Failures (refusal / max_tokens / bad JSON, twice) -> no-op action. Transport errors / BudgetExceeded raise."""

    def __init__(self, seed: int, out_dir, *, client=None, model: str | None = None, tracker=None,
                 cost_log_name: str | None = None, prompt_path: Path = COACH_PROMPT_PATH, settings: dict | None = None,
                 arm: str = COACH_ARM):
        self.seed, self.arm = seed, arm
        self.out_dir = Path(out_dir) / "coach"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._client, self.model, self._tracker = client, model, tracker
        self.cost_log_name = cost_log_name or f"{arm}_run{seed}"
        self.system_prompt = Path(prompt_path).read_text()
        self.prompt_version = Path(prompt_path).stem
        self.prompt_sha256 = _sha256(self.system_prompt)
        self.settings = {**COACH_SETTINGS, **(settings or {})}
        self.n_api_calls = 0

    # reuse LLMTuner's lazy client / tracker plumbing
    _client_and_model = LLMTuner._client_and_model
    tracker = LLMTuner.tracker

    def for_trial(self, trial: int, history: list[dict]):
        scored = [h["score"] for h in history if h.get("score") is not None and math.isfinite(h["score"])]
        earlier_best = _r(max(scored)) if scored else None

        def coach(ctx: dict) -> dict:
            return self._decide(ctx, trial, earlier_best)
        return coach

    def _decide(self, ctx: dict, trial: int, earlier_best) -> dict:
        user = build_coach_message(ctx, trial, earlier_best)
        digest = _sha256(user)
        path = self.out_dir / f"trial{trial:02d}_ep{ctx['epoch']}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            if rec.get("message_digest") == digest:
                return dict(rec["action"], reason=rec.get("reason", ""))
        from src.budget import estimate_usd

        client, model = self._client_and_model()
        attempts, action, issues, reason, source = [], None, [], "", "fallback_noop"
        for attempt in (1, 2):
            est_in = (len(self.system_prompt) + len(user)) // 3 + 100
            self.tracker.check_before(estimate_usd(model, est_in, self.settings["max_tokens"]))
            resp = client.messages.create(
                model=model, max_tokens=self.settings["max_tokens"],
                system=[{"type": "text", "text": self.system_prompt, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                thinking={"type": self.settings["thinking"]},
                output_config={"effort": self.settings["effort"],
                               "format": {"type": "json_schema", "schema": COACH_SCHEMA}},
            )
            self.n_api_calls += 1
            u = resp.usage
            usd = self.tracker.add(model, int(u.input_tokens), int(u.output_tokens),
                                   int(getattr(u, "cache_read_input_tokens", 0) or 0),
                                   int(getattr(u, "cache_creation_input_tokens", 0) or 0),
                                   tag=f"{self.arm}/run{self.seed}/trial{trial:02d}/coach_ep{ctx['epoch']}/try{attempt}")
            blocks = list(getattr(resp, "content", []) or [])
            text = next((b.text for b in blocks if getattr(b, "type", None) == "text"), "")
            err = None
            if resp.stop_reason in ("refusal", "max_tokens"):
                err = f"stop_reason={resp.stop_reason}"
            else:
                try:
                    data = json.loads(text)
                    if not isinstance(data, dict):
                        raise ValueError
                    action, issues = validate_action(data)
                    reason, source = str(data.get("reason", ""))[:500], "llm"
                except (ValueError, TypeError):
                    err = "invalid_json"
            attempts.append({"attempt": attempt, "stop_reason": resp.stop_reason, "error": err, "usd": round(usd, 6),
                             "raw_text": text})
            if action is not None:
                break
        if action is None:
            action, reason = dict(NOOP_ACTION), "coach failed twice -> no-op (see attempts)"
        rec = {"arm": self.arm, "run": self.seed, "trial": trial, "after_epoch": ctx["epoch"], "source": source,
               "action": action, "action_issues": issues, "reason": reason, "model": self.model,
               "settings": dict(self.settings), "prompt_version": self.prompt_version,
               "prompt_sha256": self.prompt_sha256, "message_digest": digest, "attempts": attempts,
               "replaced_stale": path.exists(), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_json_atomic(path, rec)
        with (self.out_dir.parent / "coach_diary.jsonl").open("a") as f:
            f.write(json.dumps({k: rec[k] for k in ("trial", "after_epoch", "source", "action", "reason")}) + "\n")
        return dict(action, reason=reason)


def make_tuner(arm: str, seed: int, **kwargs) -> Tuner:
    """C1/C2 take only the seed. The LLM arms also need `out_dir` (proposals + diary) and optionally `n_trials`,
    `client`, `model`, `tracker`, `cost_log_name`. A3's between-trial tuner is an LLMTuner (same prompt as A2); its
    in-run coach is a separate LLMCoach passed to train_trial (scripts/run_tuner.py)."""
    if arm == "C1_random":
        return RandomTuner(seed)
    if arm == "C2_tpe":
        return TPETuner(seed)
    if arm in (LLM_ARM, COACH_ARM, HYBRID_ARM):
        if "out_dir" not in kwargs:
            raise ValueError(f"{arm} needs out_dir=<run folder> (proposals are persisted there)")
        if arm == HYBRID_ARM:
            return HybridTuner(seed, **kwargs)
        return LLMTuner(seed, arm=arm, **kwargs)
    if arm.startswith("A"):
        raise NotImplementedError(f"arm {arm!r} is an exploratory LLM arm that was cut for the deadline (D19).")
    raise ValueError(f"unknown arm {arm!r}")


def _self_test() -> None:
    import numpy as np

    rng = np.random.RandomState(0)

    def fake(cfgs):
        return [{"config": c, "score": float(rng.rand())} for c in cfgs]

    for arm in ("C1_random", "C2_tpe"):
        # uninterrupted run
        t = make_tuner(arm, 3)
        hist = []
        for _ in range(8):
            c = t.ask(hist)
            h = {"config": c, "score": float(np.sin(c["lr"] * 50) + c["dropout"])}
            hist.append(h)
            t.tell(c, h["score"])
        assert hist[0]["config"] == DEFAULT_CONFIG
        # resume from 5 finished trials with a fresh tuner -> identical continuation
        t2 = make_tuner(arm, 3)
        h2 = list(hist[:5])
        for _ in range(3):
            c = t2.ask(h2)
            h = {"config": c, "score": float(np.sin(c["lr"] * 50) + c["dropout"])}
            h2.append(h)
            t2.tell(c, h["score"])
        assert [h["config"] for h in h2] == [h["config"] for h in hist], arm
    try:
        make_tuner("A0_opus_prior_only", 0)
    except NotImplementedError as e:
        assert "D19" in str(e)
    _self_test_llm()
    _self_test_hybrid_and_coach()
    print("src.tuners self-test passed")


def _self_test_hybrid_and_coach() -> None:
    """A5 hybrid + A3 coach with a MOCKED client (no API spend)."""
    import tempfile
    from types import SimpleNamespace as NS

    from src.budget import CostTracker
    from src.labels import COMPETITION_TASKS

    model = "au.anthropic.claude-sonnet-4-6"

    def resp(text, stop="end_turn"):
        return NS(id="msg_fake", model=model, stop_reason=stop, content=[NS(type="text", text=text)],
                  usage=NS(input_tokens=1500, output_tokens=300, cache_read_input_tokens=0, cache_creation_input_tokens=0))

    class FakeClient:
        def __init__(self, script):
            self.script, self.calls = list(script), []
            self.messages = self

        def create(self, **kw):
            self.calls.append(kw)
            if not self.script:
                raise AssertionError("unexpected API call")
            return self.script.pop(0)

    def cfg_json(lr):
        return json.dumps({"config": {"lr": lr, "weight_decay": 1e-4, "dropout": 0.2, "label_smoothing": 0.0,
                                      "aug_strength": 0.5, "uncertainty_policy": "zeros"},
                           "diagnosis": "d", "rationale": "r"})

    def fake_trial(cfg, t):
        s = 0.74 + 0.01 * math.sin(cfg["lr"] * 300)
        return {"config": cfg, "score": s, "final_val_auroc": {k: s for k in COMPETITION_TASKS},
                "per_epoch": [{"epoch": e, "train_loss": 0.4, "val_loss": 0.4, "val_mean_auroc": s,
                               "train_eval_mean_auroc": s, "gap_auroc": 0.0, "gap_loss": 0.0} for e in range(1, 7)]}

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tr = CostTracker(15.0, d / "c" / "x.csv", shared_glob=str(d / "c" / "*.csv"))
        # --- A5 hybrid: trials 2-4 by the LLM (3 calls, hybrid note in the message), 5-6 by TPE (no calls) ---
        cl = FakeClient([resp(cfg_json(0.002)), resp(cfg_json(0.004)), resp(cfg_json(0.0005))])
        h = make_tuner(HYBRID_ARM, 2, out_dir=d / "h", n_trials=6, client=cl, model=model, tracker=tr)
        hist = []
        for t in range(1, 7):
            hist.append(fake_trial(h.ask(hist), t))
        srcs = [json.loads((d / "h" / f"proposal{t:02d}.json").read_text())["source"] for t in range(1, 7)]
        assert srcs == ["default", "llm", "llm", "llm", "tpe", "tpe"], srcs
        assert len(cl.calls) == 3 and HYBRID_NOTE in cl.calls[0]["messages"][0]["content"]
        h2 = make_tuner(HYBRID_ARM, 2, out_dir=d / "h2", n_trials=6, client=FakeClient([]), model=model, tracker=tr)
        cfg5 = h2._propose(hist[:4], 5)["config"]
        assert cfg5 == hist[4]["config"]                                 # TPE part is a pure function of history
        silent = FakeClient([])
        h3 = make_tuner(HYBRID_ARM, 2, out_dir=d / "h", n_trials=6, client=silent, model=model, tracker=tr)
        assert [h3.ask(hist[:t]) for t in range(6)] == [x["config"] for x in hist] and silent.calls == []
        # --- A3 coach: valid action, invalid action -> no-op fields, persistence + replay, privacy ---
        ok = json.dumps({"lr_multiplier": 0.5, "weight_decay_multiplier": 2, "dropout_delta": 0.1, "aug_delta": 0,
                         "control": "continue", "reason": "val loss rising"})
        bad = json.dumps({"lr_multiplier": 7, "weight_decay_multiplier": 1, "dropout_delta": 0, "aug_delta": 0,
                          "control": "explode", "reason": "?"})
        cc = FakeClient([resp(ok), resp(bad)])
        coach = LLMCoach(0, d / "a3", client=cc, model=model, tracker=tr)
        ctx = {"epoch": 2, "epochs": 6, "config": dict(DEFAULT_CONFIG), "best_epoch": 2,
               "state": {"lr_scale": 1.0, "peak_lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2, "aug_strength": 0.5},
               "per_epoch": [{"epoch": e, "train_loss": 0.4, "val_loss": 0.41, "val_mean_auroc": 0.7, "gap_auroc": 0.01,
                              "val_auroc": {k: 0.7 for k in COMPETITION_TASKS}, "epoch_seconds": 11.0} for e in (1, 2)]}
        a = coach.for_trial(1, [])(ctx)
        assert a["lr_multiplier"] == 0.5 and a["weight_decay_multiplier"] == 2.0 and a["control"] == "continue"
        ctx4 = dict(ctx, epoch=4, per_epoch=ctx["per_epoch"] + [dict(ctx["per_epoch"][0], epoch=e) for e in (3, 4)])
        b = coach.for_trial(1, [])(ctx4)
        assert b["lr_multiplier"] == 1.0 and b["control"] == "continue"      # invalid values -> no-op
        rec4 = json.loads((d / "a3" / "coach" / "trial01_ep4.json").read_text())
        assert len(rec4["action_issues"]) == 2
        replay = LLMCoach(0, d / "a3", client=FakeClient([]), model=model, tracker=tr)
        assert replay.for_trial(1, [])(ctx)["lr_multiplier"] == 0.5          # replayed, no API call
        msg = cc.calls[0]["messages"][0]["content"].lower()
        for word in ("seconds", "seed", "sealed", "audit", "patient", "path"):
            assert word not in msg, word
        kw = cc.calls[0]
        assert kw["output_config"]["effort"] == "low" and kw["output_config"]["format"]["schema"] == COACH_SCHEMA
    print("src.tuners hybrid + coach self-test passed (mocked client, no API spend)")


def _self_test_llm() -> None:
    """LLMTuner with a MOCKED client (no API spend): parsing, clipping, retry/fallback, resume replay, costs, privacy."""
    import csv
    import tempfile
    from types import SimpleNamespace as NS

    from src.budget import BudgetExceeded, CostTracker
    from src.labels import COMPETITION_TASKS

    model = "au.anthropic.claude-sonnet-4-6"

    def resp(text, stop="end_turn", thinking="curves look fine"):
        return NS(id="msg_fake", model=model, stop_reason=stop,
                  content=[NS(type="thinking", thinking=thinking), NS(type="text", text=text)],
                  usage=NS(input_tokens=3000, output_tokens=800, cache_read_input_tokens=0,
                           cache_creation_input_tokens=0))

    class FakeClient:
        def __init__(self, script):
            self.script, self.calls = list(script), []
            self.messages = self

        def create(self, **kw):
            self.calls.append(kw)
            if not self.script:
                raise AssertionError("unexpected API call")
            return self.script.pop(0)

    def good(**cfg):
        c = {"lr": 0.002, "weight_decay": 1e-4, "dropout": 0.3, "label_smoothing": 0.05, "aug_strength": 0.4,
             "uncertainty_policy": "ones"}
        c.update(cfg)
        return json.dumps({"config": c, "diagnosis": "mild overfitting", "rationale": "more regularisation"})

    def fake_trial(cfg, t):
        score = 0.74 + 0.001 * t
        return {"config": cfg, "config_issues": [], "score": score, "seed": 1000 + t, "device": "cuda",
                "total_seconds": 99.0, "final_val_auroc": {k: score for k in COMPETITION_TASKS},
                "per_epoch": [{"epoch": e, "train_loss": 0.5 - 0.01 * e, "val_loss": 0.45, "val_mean_auroc": score,
                               "train_eval_mean_auroc": score + 0.02, "gap_auroc": 0.02, "gap_loss": 0.01,
                               "epoch_seconds": 11.0, "val_open_mean_auroc": score} for e in range(1, 7)]}

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        log = d / "costs" / "A2_run0.csv"
        tracker = CostTracker(15.0, log, shared_glob=str(d / "costs" / "*.csv"))
        script = [resp(good(lr=5.0)),                                  # trial 2: lr out of range -> clipped
                  resp("not json at all"), resp(good(dropout=0.1)),     # trial 3: bad JSON, retry succeeds
                  resp("", stop="refusal"), resp("{}", stop="max_tokens")]   # trial 4: two failures -> fallback
        client = FakeClient(script)
        tuner = make_tuner(LLM_ARM, 0, out_dir=d / "run0", n_trials=4, client=client, model=model, tracker=tracker)
        hist = []
        for t in range(1, 5):
            cfg = tuner.ask(hist)
            hist.append(fake_trial(cfg, t))
        assert hist[0]["config"] == DEFAULT_CONFIG and len(client.calls) == 5
        assert hist[1]["config"]["lr"] == 3e-2                         # clipped into SEARCH_SPACE
        p2 = json.loads((d / "run0" / "proposal02.json").read_text())
        assert p2["source"] == "llm" and any("clipped" in i for i in p2["config_issues"]) and p2["raw_config"]["lr"] == 5.0
        p3 = json.loads((d / "run0" / "proposal03.json").read_text())
        assert p3["attempts"][0]["error"] == "invalid_json" and hist[2]["config"]["dropout"] == 0.1
        p4 = json.loads((d / "run0" / "proposal04.json").read_text())
        assert p4["source"] == "fallback_incumbent" and hist[3]["config"] == hist[2]["config"]   # incumbent = trial 3
        # request shape: cached system prompt, structured output, effort, adaptive thinking, no sampling params
        kw = client.calls[0]
        assert kw["system"][0]["cache_control"] == {"type": "ephemeral"} and kw["thinking"] == {"type": "adaptive"}
        assert kw["output_config"]["format"]["type"] == "json_schema" and kw["output_config"]["effort"] == "medium"
        assert not {"temperature", "top_p", "top_k"} & set(kw)
        # privacy whitelist: only config + aggregate metrics reach the LLM
        payload = json.loads(client.calls[-1]["messages"][0]["content"].split("\n", 1)[1].rsplit("\n\nPropose", 1)[0])
        assert set(payload["history"][0]) == {"trial", "config", "curve", "final"}
        msg = client.calls[-1]["messages"][0]["content"].lower()
        for bad in ("seed", "sealed", "audit", "official", "path", "patient", "device", "seconds", "val_open", "npz"):
            assert bad not in msg, bad
        assert "{{" not in kw["system"][0]["text"] and "uncertainty_policy" in kw["system"][0]["text"]
        # costs: one CSV row per API call, priced from the real usage
        with log.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 5 and abs(tracker.spent - 5 * (3000 * 3.30 + 800 * 16.50) / 1e6) < 1e-6
        # resume: a fresh tuner on the same folder replays persisted proposals and makes NO API calls
        silent = FakeClient([])
        t2 = make_tuner(LLM_ARM, 0, out_dir=d / "run0", n_trials=4, client=silent, model=model, tracker=tracker)
        for t in range(1, 5):
            assert t2.ask(hist[:t - 1]) == hist[t - 1]["config"]
        assert silent.calls == []
        diary = [json.loads(x) for x in (d / "run0" / "diary.jsonl").read_text().splitlines()]
        assert [e["trial"] for e in diary] == [1, 2, 3, 4]
        # a proposal made from a different history is never silently replayed
        changed = [dict(h) for h in hist[:2]]
        changed[1]["score"] = 0.6
        try:
            t2.ask(changed)
        except RuntimeError:
            pass
        else:
            raise AssertionError("history mismatch must raise")
        # budget: a call that could exceed the cap is blocked BEFORE it is made
        broke = FakeClient([resp(good())])
        t3 = make_tuner(LLM_ARM, 1, out_dir=d / "run1", n_trials=4, client=broke, model=model,
                        tracker=CostTracker(tracker.spent + 0.01, d / "costs" / "A2_run1.csv",
                                            shared_glob=str(d / "costs" / "*.csv")))
        t3.ask([])                                                     # trial 1: no call needed
        try:
            t3.ask([fake_trial(DEFAULT_CONFIG, 1)])
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("BudgetExceeded expected")
        assert broke.calls == [] and not (d / "run1" / "proposal02.json").exists()
    print("src.tuners LLM self-test passed (mocked client, no API spend)")


if __name__ == "__main__":
    _self_test()
