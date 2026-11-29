"""Run one tuning run of one arm: 12 trials x 6 epochs of the CNN, tuner = random search, TPE or the LLM (A2).

    python scripts/run_tuner.py --arm C2_tpe --run 0
    python scripts/run_tuner.py --arm C1_random --run 3 --device cuda
    python scripts/run_tuner.py --arm C2_tpe --run 0 --trials 3 --epochs 1 --limit-train 512 --tag _smoke   # smoke test
    AWS_PROFILE=VELM python scripts/run_tuner.py --arm A2_llm_tuner --run 0 --trials 4 --tag pilot_a2   # LLM pilot

The LLM arm (src.tuners.LLMTuner, docs/05) calls Claude Sonnet 4.6 on Amazon Bedrock before trials 2..N; every call
goes through src.budget.CostTracker (hard cap) and every proposal is persisted before its trial trains.

Fairness (docs/01 §4): run K of every arm uses tuner seed K; trial t of run K trains with seed 1000*K + t in every
arm, so trial 1 (DEFAULT_CONFIG) is the identical experiment in all arms. Resumable: finished trial JSONs are
loaded as history and skipped. Only validation metrics are printed; audit/official predictions are written sealed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:  # local runs: LLM_PROVIDER / AWS_PROFILE / ... from .env (never overrides the real environment, e.g. Colab)
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except ImportError:
    pass
from src.config import PATHS, TRIALS_PER_RUN  # noqa: E402
from src.data import load_bundle  # noqa: E402
from src.search_space import FIXED_TRAINING  # noqa: E402
from src.train import device_label, format_epoch, pick_device, train_trial  # noqa: E402
from src.tuners import make_tuner  # noqa: E402


def trial_seed(run: int, trial: int) -> int:
    return 1000 * run + trial


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def load_history(out_dir: Path) -> list[dict]:
    hist = []
    for i in range(1, 1000):
        p = out_dir / f"trial{i:02d}.json"
        if not p.exists():
            break
        hist.append(json.loads(p.read_text()))
    return hist


def run_summary(arm: str, run: int, history: list[dict], device: str, n_trials: int) -> dict:
    scores = [h["score"] for h in history]
    finite = [i for i, s in enumerate(scores) if s is not None and math.isfinite(s)]
    # failed (NaN) trials can never be selected; ties -> earliest
    best = max(finite, key=lambda i: (scores[i], -i)) if finite else None
    return {
        "arm": arm, "run": run, "tuner_seed": run, "trials_planned": n_trials, "trials_done": len(history),
        "scores": scores,
        "selected_trial": None if best is None else best + 1,
        "selected_score": None if best is None else scores[best],
        "selected_config": None if best is None else history[best]["config"],
        "device": device,
        "total_seconds": sum(h["total_seconds"] for h in history),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True,
                    choices=["C1_random", "C2_tpe", "A2_llm_tuner", "A3_llm_coach", "A5_llm_tpe_hybrid"])
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--trials", type=int, default=TRIALS_PER_RUN)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--tag", default=None, help="output sub-folder; smoke tests MUST use e.g. _smoke")
    ap.add_argument("--limit-train", type=int, default=None, help="smoke tests only")
    ap.add_argument("--epochs", type=int, default=FIXED_TRAINING["epochs_per_trial"], help="smoke tests only")
    args = ap.parse_args()

    base = PATHS.tuning / args.tag if args.tag else PATHS.tuning
    out_dir = base / args.arm / f"run{args.run}"
    (out_dir / "sealed").mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    arch, size = FIXED_TRAINING["architecture"], FIXED_TRAINING["image_size"]
    history = load_history(out_dir)
    llm_kwargs, coach = {}, None
    if args.arm in ("A2_llm_tuner", "A3_llm_coach", "A5_llm_tpe_hybrid"):
        tag = (args.tag or "").strip("_")
        llm_kwargs = {"out_dir": out_dir, "n_trials": args.trials,
                      "cost_log_name": f"{tag + '_' if tag else ''}{args.arm}_run{args.run}"}
    tuner = make_tuner(args.arm, args.run, **llm_kwargs)
    if args.arm == "A3_llm_coach":                      # exploratory: in-run coach (docs/07 amendment 1)
        from src.tuners import LLMCoach
        coach = LLMCoach(args.run, out_dir, cost_log_name=llm_kwargs["cost_log_name"] + "_coach")
    print(f"[{args.arm} run{args.run}] device={device_label(device)} epochs={args.epochs} "
          f"limit_train={args.limit_train} resume_from={len(history)} out={out_dir}", flush=True)
    if len(history) >= args.trials:
        print("nothing to do: all trials already finished")
    bundle = load_bundle(size, device) if len(history) < args.trials else None

    for t in range(len(history) + 1, args.trials + 1):
        cfg = tuner.ask(history)
        seed = trial_seed(args.run, t)
        cfg_s = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in cfg.items())
        print(f"trial {t:02d}/{args.trials} seed={seed} {cfg_s}", flush=True)
        rec = getattr(tuner, "last_record", None)
        if rec and rec.get("source") == "tpe":
            print("  [tpe] Bayesian-optimisation proposal (hybrid arm, no LLM call)", flush=True)
        elif rec and rec.get("source") != "default":
            print(f"  LLM [{rec['source']}] diagnosis: {rec.get('diagnosis', '')}\n"
                  f"  LLM rationale: {rec.get('rationale', '')}", flush=True)
        res = train_trial(cfg, arch=arch, image_size=size, seed=seed, bundle=bundle, device=device,
                          epochs=args.epochs, limit_train=args.limit_train,
                          sealed_path=out_dir / "sealed" / f"trial{t:02d}.npz",
                          log=lambda r: print(format_epoch(r), flush=True),
                          coach=None if coach is None else coach.for_trial(t, history))
        for a in res.get("coach_actions", []):
            print(f"  COACH after ep{a['after_epoch']}: lr x{a['lr_multiplier']} wd x{a['weight_decay_multiplier']} "
                  f"dropout {a['dropout_delta']:+} aug {a['aug_delta']:+} {a['control']} - {a.get('reason', '')}", flush=True)
        res.update({"arm": args.arm, "run": args.run, "tuner_seed": args.run, "trial": t,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_json_atomic(out_dir / f"trial{t:02d}.json", res)
        history.append(res)
        tuner.tell(cfg, res["score"])
        write_json_atomic(out_dir / "run.json", run_summary(args.arm, args.run, history, device_label(device),
                                                            args.trials))
        print(f"trial {t:02d} done: val_mean_auroc={res['score']:.4f} ({res['total_seconds']:.0f}s)", flush=True)

    if history:
        s = run_summary(args.arm, args.run, history, device_label(device), args.trials)
        write_json_atomic(out_dir / "run.json", s)
        print(f"[{args.arm} run{args.run}] selected trial {s['selected_trial']} "
              f"val_mean_auroc={s['selected_score']:.4f}  total {s['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
