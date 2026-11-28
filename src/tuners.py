"""Tuner interface + the two conventional tuners (C1 random search, C2 Optuna TPE).

A tuner proposes the next config from the finished-trial history; the training loop (scripts/run_tuner.py) never
changes when a new tuner is added. `history` is the list of finished trial dicts as returned by
`src.train.train_trial` (each has at least "config" and "score"; "per_epoch" holds the training curves).

To add the LLM tuner (arms A*), subclass `Tuner` and register it in `make_tuner` (docs/05). It must start from
DEFAULT_CONFIG as trial 1 and stay inside SEARCH_SPACE like every other arm.

Resume: `ask(history)` is a pure function of (seed, history): rebuilding a tuner from the finished trials and
asking again continues the same sequence an uninterrupted run would have produced.
"""
from __future__ import annotations

import math
import random

from src.search_space import DEFAULT_CONFIG, SEARCH_SPACE, Choice, Float, Int, make_tpe_sampler, sample_random, \
    suggest_optuna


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


def make_tuner(arm: str, seed: int) -> Tuner:
    if arm == "C1_random":
        return RandomTuner(seed)
    if arm == "C2_tpe":
        return TPETuner(seed)
    if arm.startswith("A"):
        raise NotImplementedError(
            f"arm {arm!r} is an LLM-tuner arm: the LLM tuner plugs in here (see docs/05_LLM_TUNER_SPEC.md). "
            "Subclass src.tuners.Tuner, route calls through src.budget.CostTracker, and register it in make_tuner.")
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
        make_tuner("A2_opus_tuner", 0)
    except NotImplementedError as e:
        assert "docs/05" in str(e)
    print("src.tuners self-test passed")


if __name__ == "__main__":
    _self_test()
