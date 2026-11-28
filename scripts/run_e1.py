"""E1 model design (docs/01 §4): Dense baseline M1 (MLP, 64 px) vs the CNN M2 (cnn4, 128 px), DEFAULT_CONFIG, seed 0.

    python scripts/run_e1.py [--device auto] [--epochs 6]
    python scripts/run_e1.py --limit-train 512 --epochs 1 --tag _smoke        # smoke test (no table/figure)

Writes outputs/tuning[/<tag>]/E1/<model>.json (+ sealed/<model>.npz), and - only without --limit-train -
outputs/tables/e1_models[_<tag>].csv and outputs/figures/e1_learning_curves[_<tag>].png. Validation metrics only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import PATHS  # noqa: E402
from src.data import load_bundle  # noqa: E402
from src.labels import COMPETITION_TASKS  # noqa: E402
from src.search_space import DEFAULT_CONFIG, FIXED_TRAINING  # noqa: E402
from src.train import device_label, format_epoch, pick_device, train_trial  # noqa: E402

MODELS = {"M1_mlp": ("mlp", 64), "M2_cnn4": ("cnn4", 128)}
LABELS = {"M1_mlp": "M1 Dense (MLP, 64 px)", "M2_cnn4": "M2 CNN (cnn4, 128 px)"}
SEED = 0


def write_table_and_figure(results: dict[str, dict], tag: str | None) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suffix = "_" + tag.lstrip("_") if tag else ""
    rows = []
    for name, r in results.items():
        row = {"model": name, "arch": r["arch"], "image_size": r["image_size"], "n_params": r["n_params"],
               "val_mean_auroc": r["score"]}
        row.update({f"val_auroc_{t}": r["final_val_auroc"][t] for t in COMPETITION_TASKS})
        row["mean_epoch_seconds"] = float(np.mean([e["epoch_seconds"] for e in r["per_epoch"]]))
        row["device"] = r["device"]
        rows.append(row)
    PATHS.tables.mkdir(parents=True, exist_ok=True)
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    csv = PATHS.tables / f"e1_models{suffix}.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"M1_mlp": "#d95f02", "M2_cnn4": "#1b9e77"}
    for name, r in results.items():
        ep = [e["epoch"] for e in r["per_epoch"]]
        c = colors[name]
        axes[0].plot(ep, [e["train_loss"] for e in r["per_epoch"]], "--o", color=c, label=f"{LABELS[name]} train")
        axes[0].plot(ep, [e["val_loss"] for e in r["per_epoch"]], "-o", color=c, label=f"{LABELS[name]} val")
        axes[1].plot(ep, [e["val_mean_auroc"] for e in r["per_epoch"]], "-o", color=c, label=LABELS[name])
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss (masked BCE)"); axes[0].set_title("Training and validation loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation mean AUROC (5 tasks)")
    axes[1].set_title("Validation AUROC")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_xticks(sorted({e["epoch"] for r in results.values() for e in r["per_epoch"]}))
    fig.tight_layout()
    png = PATHS.figures / f"e1_learning_curves{suffix}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return csv, png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit-train", type=int, default=None, help="smoke tests only")
    ap.add_argument("--epochs", type=int, default=FIXED_TRAINING["epochs_per_trial"])
    args = ap.parse_args()

    device = pick_device(args.device)
    out_dir = (PATHS.tuning / args.tag if args.tag else PATHS.tuning) / "E1"
    (out_dir / "sealed").mkdir(parents=True, exist_ok=True)
    print(f"[E1] device={device_label(device)} epochs={args.epochs} limit_train={args.limit_train}", flush=True)

    results = {}
    for name, (arch, size) in MODELS.items():
        print(f"{name}: {arch} @ {size}px", flush=True)
        bundle = load_bundle(size, device)
        res = train_trial(DEFAULT_CONFIG, arch=arch, image_size=size, seed=SEED, bundle=bundle, device=device,
                          epochs=args.epochs, limit_train=args.limit_train,
                          sealed_path=out_dir / "sealed" / f"{name}.npz",
                          log=lambda r: print(format_epoch(r), flush=True))
        res["model"] = name
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2))
        print(f"{name} done: val_mean_auroc={res['score']:.4f} params={res['n_params']:,}", flush=True)
        results[name] = res
        del bundle

    if args.limit_train is None:
        csv, png = write_table_and_figure(results, args.tag)
        print(f"wrote {csv} and {png}")


if __name__ == "__main__":
    main()
