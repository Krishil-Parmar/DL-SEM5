"""The ONE hyperparameter search space shared by every tuner, plus the fixed settings and shared starting config.

Fairness rule (docs/01 §4): every arm (random search, Optuna TPE, the LLM tuners) draws from exactly
SEARCH_SPACE, uses exactly FIXED_TRAINING, gets the same number of trials, and starts from DEFAULT_CONFIG as
trial 1. Only the *tuner* differs between arms - that is what makes "other parameters kept the same" true.

Run `python -m src.search_space` for a self-test.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Float:
    low: float
    high: float
    log: bool = False


@dataclass(frozen=True)
class Int:
    low: int
    high: int


@dataclass(frozen=True)
class Choice:
    options: tuple


# FIXED for every trial of every arm, so one trial costs the same compute regardless of tuner (Codex review,
# docs/02 D13). The architecture itself is chosen conventionally in E1, before tuning starts.
FIXED_TRAINING: dict[str, Any] = {
    "image_size": 128,
    "architecture": "cnn4",      # 4 conv blocks (conv-BN-ReLU x2 + maxpool), widths 32-64-128-256, GAP, 5 sigmoid outputs
    "batch_size": 64,
    "optimizer": "adamw",
    "lr_schedule": "cosine",
    "warmup_epochs": 1,
    "epochs_per_trial": 6,       # identical horizon for every trial; no pruning in any arm
}

# The tuned hyperparameters: training knobs of a CNN trained from scratch (5-task multi-label, masked BCE).
SEARCH_SPACE: dict[str, Float | Int | Choice] = {
    "lr": Float(1e-4, 3e-2, log=True),
    "weight_decay": Float(1e-6, 1e-2, log=True),
    "dropout": Float(0.0, 0.5),
    "label_smoothing": Float(0.0, 0.2),              # multi-label: y -> y*(1-eps) + 0.5*eps
    "aug_strength": Float(0.0, 1.0),                 # scales rotation/translation/contrast jitter; no horizontal flips
    "uncertainty_policy": Choice(("zeros", "ones", "ignore")),  # TRAINING labels only; evaluation labels are fixed
}

# Sensible hand-picked default = trial 1 for EVERY tuner (so no tuner wins just by a better first guess).
DEFAULT_CONFIG: dict[str, Any] = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.2,
    "label_smoothing": 0.0,
    "aug_strength": 0.5,
    "uncertainty_policy": "zeros",
}

# EXPLORATORY arm A3 only. Bounded in-run actions the coach may take every COACH_INTERVAL epochs, applied by the
# training loop and re-validated against SEARCH_SPACE bounds. Epochs discarded by a rollback still count
# against the arm's budget.
COACH_INTERVAL = 2
COACH_ACTIONS: dict[str, tuple] = {
    "lr_multiplier": (0.5, 1.0, 2.0),
    "weight_decay_multiplier": (0.5, 1.0, 2.0),
    "dropout_delta": (-0.1, 0.0, 0.1),
    "aug_delta": (-0.2, 0.0, 0.2),
    "control": ("continue", "stop", "rollback_to_best"),
}


def validate_config(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return (clean_config, issues). Never raises on bad LLM output: fills missing keys from DEFAULT_CONFIG,
    drops unknown keys, clips numbers into bounds, replaces invalid choices with the default.
    Log every issue - an arm that constantly needs fixing is itself a finding."""
    clean: dict[str, Any] = {}
    issues: list[str] = []
    for key in cfg:
        if key not in SEARCH_SPACE:
            issues.append(f"dropped unknown key {key!r}")
    for key, spec in SEARCH_SPACE.items():
        if key not in cfg:
            clean[key] = DEFAULT_CONFIG[key]
            issues.append(f"missing {key!r} -> default")
            continue
        val = cfg[key]
        if isinstance(spec, Choice):
            if val in spec.options:
                clean[key] = val
            else:
                # tolerate "64" vs 64
                match = [o for o in spec.options if str(o) == str(val)]
                clean[key] = match[0] if match else DEFAULT_CONFIG[key]
                if not match:
                    issues.append(f"{key}={val!r} not in {spec.options} -> default")
            continue
        try:
            num = float(val)
            if math.isnan(num):
                raise ValueError
        except (TypeError, ValueError):
            clean[key] = DEFAULT_CONFIG[key]
            issues.append(f"{key}={val!r} not numeric -> default")
            continue
        clipped = min(max(num, spec.low), spec.high)
        if clipped != num:
            issues.append(f"{key}={num} clipped to {clipped}")
        clean[key] = int(round(clipped)) if isinstance(spec, Int) else clipped
    return clean, issues


def sample_random(rng: random.Random) -> dict[str, Any]:
    """Uniform (log-uniform where log=True) sample - used by the random-search arm (C1)."""
    cfg: dict[str, Any] = {}
    for key, spec in SEARCH_SPACE.items():
        if isinstance(spec, Choice):
            cfg[key] = rng.choice(spec.options)
        elif isinstance(spec, Int):
            cfg[key] = rng.randint(spec.low, spec.high)
        elif spec.log:
            cfg[key] = math.exp(rng.uniform(math.log(spec.low), math.log(spec.high)))
        else:
            cfg[key] = rng.uniform(spec.low, spec.high)
    return validate_config(cfg)[0]


def make_tpe_sampler(seed: int):
    """The predeclared conventional BO baseline (arm C2): TPE with n_startup_trials=4 (Optuna's default of 10
    would leave TPE almost no model-guided trials in a 12-trial budget), multivariate=True."""
    import optuna

    return optuna.samplers.TPESampler(n_startup_trials=4, multivariate=True, seed=seed)


def suggest_optuna(trial) -> dict[str, Any]:
    """Map SEARCH_SPACE onto an optuna.Trial - used by the TPE arm (C2) so its space is identical.
    Enqueue DEFAULT_CONFIG first with study.enqueue_trial(DEFAULT_CONFIG)."""
    cfg: dict[str, Any] = {}
    for key, spec in SEARCH_SPACE.items():
        if isinstance(spec, Choice):
            cfg[key] = trial.suggest_categorical(key, list(spec.options))
        elif isinstance(spec, Int):
            cfg[key] = trial.suggest_int(key, spec.low, spec.high)
        else:
            cfg[key] = trial.suggest_float(key, spec.low, spec.high, log=spec.log)
    return validate_config(cfg)[0]


def describe_space() -> str:
    """Plain-text description of the space for LLM prompts (the LLM sees ONLY this + metrics, never data)."""
    lines = []
    for key, spec in SEARCH_SPACE.items():
        if isinstance(spec, Choice):
            lines.append(f"- {key}: one of {list(spec.options)}")
        elif isinstance(spec, Int):
            lines.append(f"- {key}: integer in [{spec.low}, {spec.high}]")
        else:
            scale = "log scale" if spec.log else "linear"
            lines.append(f"- {key}: float in [{spec.low:g}, {spec.high:g}] ({scale})")
    lines.append(f"Fixed for every trial (not tunable): {FIXED_TRAINING}")
    lines.append(f"Default (trial 1): {DEFAULT_CONFIG}")
    return "\n".join(lines)


def _self_test() -> None:
    clean, issues = validate_config(DEFAULT_CONFIG)
    assert clean == DEFAULT_CONFIG and issues == [], issues
    bad = {"lr": 5.0, "dropout": "0.3", "uncertainty_policy": "maybe", "weight_decay": None, "foo": 1}
    clean, issues = validate_config(bad)
    assert clean["lr"] == 3e-2 and clean["dropout"] == 0.3
    assert clean["uncertainty_policy"] == "zeros" and clean["weight_decay"] == DEFAULT_CONFIG["weight_decay"]
    assert "foo" not in clean and any("unknown" in i for i in issues) and any("missing" in i for i in issues)
    rng = random.Random(0)
    for _ in range(200):
        c = sample_random(rng)
        assert validate_config(c)[1] == [], validate_config(c)[1]
    assert "uncertainty_policy" in describe_space()
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=make_tpe_sampler(seed=0))
        study.enqueue_trial(DEFAULT_CONFIG)
        first = suggest_optuna(study.ask())
        assert first == DEFAULT_CONFIG, first
        print("optuna mapping ok")
    except ImportError:
        print("optuna not installed - skipped optuna check")
    print("src.search_space self-test passed")


if __name__ == "__main__":
    _self_test()
