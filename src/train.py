"""One training trial: train a CNN (or the MLP baseline) for a FIXED number of epochs and report val metrics.

Scoring rule (fixed horizon): a trial's score is the FINAL-epoch `val_mean_auroc` on the pooled
val_open + val_guarded split. There is no early stopping, no checkpoint picking and no pruning, so every
tuner arm spends exactly the same compute per trial (docs/01 §4, docs/02 D13).

Audit firewall: the `audit` and `official_valid` splits are never scored here. After the last epoch their
predicted probabilities (float16) and manifest row indices are written to `sealed_path` (an .npz) and nothing
else; no metric computed on them is printed, logged or returned.

`python -m src.train` runs a tiny self-test (512 train images, 1 epoch).
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.data import Bundle, augment, load_bundle, normalise, training_labels
from src.labels import COMPETITION_TASKS
from src.models import build_model, count_params
from src.search_space import COACH_INTERVAL, DEFAULT_CONFIG, FIXED_TRAINING, SEARCH_SPACE, validate_config

EVAL_BATCH = 512
TRAIN_EVAL_N = 2500


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    return torch.cuda.get_device_name() if device.type == "cuda" else device.type


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _auroc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Per-task AUROC. NaN if a task has one class, or if predictions are non-finite (a diverged trial is scored
    NaN = failed, identically in every arm, instead of crashing the run)."""
    out = {}
    for j, task in enumerate(COMPETITION_TASKS):
        ok = len(np.unique(y[:, j])) == 2 and np.isfinite(p[:, j]).all()
        out[task] = float(roc_auc_score(y[:, j], p[:, j])) if ok else float("nan")
    return out


def _nanmean(d: dict[str, float]) -> float:
    v = [x for x in d.values() if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


@torch.no_grad()
def _predict(model, x_uint8: torch.Tensor, bundle: Bundle, device: torch.device, amp: bool) -> torch.Tensor:
    """Logits (float32, on `device`) for a uint8 [N,H,W] tensor, eval mode, batches of 512."""
    model.eval()
    outs = []
    for i in range(0, len(x_uint8), EVAL_BATCH):
        xb = normalise(x_uint8[i:i + EVAL_BATCH], bundle)
        if device.type == "cuda":
            xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            outs.append(model(xb).float())
    return torch.cat(outs)


def _eval_block(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, np.ndarray, np.ndarray]:
    loss = F.binary_cross_entropy_with_logits(logits, y).item()
    return loss, torch.sigmoid(logits).cpu().numpy(), y.cpu().numpy()


def _lr_at(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Per-step schedule: linear warmup, then cosine decay to 0 at the end of training."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    denom = max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * (step - warmup_steps) / denom))


def train_trial(config: dict, *, arch: str, image_size: int, seed: int, bundle: Bundle, device,
                epochs: int = FIXED_TRAINING["epochs_per_trial"], limit_train: int | None = None,
                sealed_path: str | os.PathLike | None = None,
                log: Callable[[dict], None] | None = None,
                coach: Callable[[dict], dict] | None = None) -> dict:
    """Train one trial and return a JSON-serialisable result dict (see module docstring for the scoring rule).

    `log` (optional) is called with each per-epoch telemetry dict (val/train metrics only).

    `coach` (optional, EXPLORATORY arm A3 only, docs/07 amendment 1): called after every COACH_INTERVAL-th epoch
    except the last, with this trial's telemetry so far; returns one bounded action (src.search_space.COACH_ACTIONS):
    LR / weight-decay multipliers, dropout / augmentation deltas, and continue | stop | rollback_to_best. Actions are
    clipped to SEARCH_SPACE bounds and never add epochs (a stopped trial scores its last finished epoch; a rollback
    reloads the best epoch's weights + optimiser state and keeps training). With `coach=None` (every other arm) the
    code path is unchanged.
    """
    device = torch.device(device)
    if bundle.image_size != image_size:
        raise ValueError(f"bundle has image_size={bundle.image_size}, trial asked for {image_size}")
    cfg, issues = validate_config(config)
    t_start = time.time()
    _seed_everything(seed)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = cuda  # bf16 autocast only on CUDA; MPS/CPU run plain fp32

    model = build_model(arch, cfg["dropout"]).to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    # --- data -------------------------------------------------------------------------------------
    sp = bundle.splits
    train = sp["train"]
    n_train = len(train) if limit_train is None else min(int(limit_train), len(train))
    y_tr_all, m_tr_all = training_labels(train, cfg["uncertainty_policy"], cfg["label_smoothing"], device)
    y_tr, m_tr, x_tr = y_tr_all[:n_train], m_tr_all[:n_train], train.x[:n_train]

    val_x = torch.cat([sp["val_open"].x, sp["val_guarded"].x])
    val_y = torch.cat([sp["val_open"].eval_y, sp["val_guarded"].eval_y])
    n_open = len(sp["val_open"])
    sub = np.random.RandomState(0).choice(n_train, size=min(TRAIN_EVAL_N, n_train), replace=False)
    sub_t = torch.from_numpy(sub).to(device)
    sub_x, sub_y = train.x[:n_train][sub_t], train.eval_y[:n_train][sub_t]

    # --- schedule -----------------------------------------------------------------------------------
    bs = FIXED_TRAINING["batch_size"]
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(FIXED_TRAINING["warmup_epochs"] * steps_per_epoch, total_steps)
    gen = torch.Generator().manual_seed(seed)  # shuffle order + augmentation randomness (CPU, device-independent)

    per_epoch: list[dict] = []
    step = 0
    aug_s = cfg["aug_strength"]          # coach (A3) may change these three during the trial
    lr_scale = 1.0
    coach_actions: list[dict] = []
    best_state = None                    # (val_mean_auroc, epoch, model state, optimiser state) - coach rollback only
    stopped_early = False
    for epoch in range(1, epochs + 1):
        sync(device)
        t_ep = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(device)
        loss_sum = torch.zeros((), device=device)
        n_seen = 0
        lr = cfg["lr"]
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm needs >= 2 samples
                continue
            lr = _lr_at(step, cfg["lr"], warmup_steps, total_steps)
            if coach is not None:
                lr = lr * lr_scale
            for g in opt.param_groups:
                g["lr"] = lr
            xb = augment(x_tr[idx].float().unsqueeze(1) / 255.0, aug_s, gen)
            xb = (xb - bundle.mean) / bundle.std
            if cuda:
                xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(xb)
            per = F.binary_cross_entropy_with_logits(logits.float(), y_tr[idx], reduction="none")
            mb = m_tr[idx]
            loss = (per * mb).sum() / mb.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
            n_seen += len(idx)
            step += 1
        train_loss = float(loss_sum.item() / max(n_seen, 1))
        sync(device)
        train_seconds = time.time() - t_ep

        t_ev = time.time()
        v_loss, v_prob, v_y = _eval_block(_predict(model, val_x, bundle, device, amp), val_y)
        tr_loss, tr_prob, tr_y = _eval_block(_predict(model, sub_x, bundle, device, amp), sub_y)
        v_auc = _auroc(v_y, v_prob)
        tr_auc = _nanmean(_auroc(tr_y, tr_prob))
        v_mean = _nanmean(v_auc)
        rec = {
            "epoch": epoch,
            "lr_end": float(lr),
            "train_loss": train_loss,
            "val_loss": v_loss,
            "val_auroc": v_auc,
            "val_mean_auroc": v_mean,
            "val_open_mean_auroc": _nanmean(_auroc(v_y[:n_open], v_prob[:n_open])),
            "val_guarded_mean_auroc": _nanmean(_auroc(v_y[n_open:], v_prob[n_open:])),
            "train_eval_loss": tr_loss,
            "train_eval_mean_auroc": tr_auc,
            "gap_auroc": tr_auc - v_mean,
            "gap_loss": v_loss - tr_loss,
            "epoch_seconds": train_seconds,   # training pass only
            "eval_seconds": time.time() - t_ev,
        }
        per_epoch.append(rec)
        if log is not None:
            log(rec)

        # --- coach (exploratory arm A3 only) ------------------------------------------------------------------
        if coach is not None:
            if best_state is None or (math.isfinite(v_mean) and v_mean > best_state[0]):
                best_state = (v_mean, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()},
                              copy.deepcopy(opt.state_dict()))
            if epoch % COACH_INTERVAL == 0 and epoch < epochs:
                state = {"lr_scale": lr_scale, "peak_lr": cfg["lr"] * lr_scale,
                         "weight_decay": opt.param_groups[0]["weight_decay"],
                         "dropout": next((m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)), None),
                         "aug_strength": aug_s}
                act = coach({"epoch": epoch, "epochs": epochs, "config": dict(cfg), "state": state,
                             "per_epoch": [dict(r) for r in per_epoch], "best_epoch": best_state[1]})
                lr_lo, lr_hi = SEARCH_SPACE["lr"].low, SEARCH_SPACE["lr"].high
                lr_scale = min(max(lr_scale * float(act.get("lr_multiplier", 1.0)), lr_lo / cfg["lr"]), lr_hi / cfg["lr"])
                wd_spec = SEARCH_SPACE["weight_decay"]
                for g in opt.param_groups:
                    g["weight_decay"] = min(max(g["weight_decay"] * float(act.get("weight_decay_multiplier", 1.0)),
                                                wd_spec.low), wd_spec.high)
                for m in model.modules():
                    if isinstance(m, torch.nn.Dropout):
                        m.p = min(max(m.p + float(act.get("dropout_delta", 0.0)), 0.0), SEARCH_SPACE["dropout"].high)
                aug_s = min(max(aug_s + float(act.get("aug_delta", 0.0)), 0.0), SEARCH_SPACE["aug_strength"].high)
                control = act.get("control", "continue")
                applied = {"after_epoch": epoch, **act, "applied": {
                    "lr_scale": lr_scale, "weight_decay": opt.param_groups[0]["weight_decay"],
                    "dropout": next((m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)), None),
                    "aug_strength": aug_s}}
                if control == "rollback_to_best" and best_state is not None and best_state[1] != epoch:
                    model.load_state_dict(best_state[2])
                    opt.load_state_dict(best_state[3])
                    for g in opt.param_groups:          # keep the coach's (possibly new) weight decay after reload
                        g["weight_decay"] = applied["applied"]["weight_decay"]
                    applied["rolled_back_to_epoch"] = best_state[1]
                coach_actions.append(applied)
                rec["coach_action"] = applied
                if control == "stop":
                    stopped_early = True
                    break

    # --- sealed predictions (never scored) --------------------------------------------------------
    if sealed_path is not None:
        arrays = {}
        for name in ("audit", "official_valid"):
            s = sp[name]
            prob = torch.sigmoid(_predict(model, s.x, bundle, device, amp)).cpu().numpy().astype(np.float16)
            arrays[f"{name}_idx"] = s.idx.astype(np.int64)
            arrays[f"{name}_prob"] = prob
        sealed_path = os.fspath(sealed_path)
        os.makedirs(os.path.dirname(os.path.abspath(sealed_path)), exist_ok=True)
        tmp = sealed_path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, sealed_path)

    final = per_epoch[-1]
    return {
        "config": cfg,
        "config_issues": issues,
        "arch": arch,
        "image_size": image_size,
        "seed": seed,
        "epochs": epochs,
        "fixed_training": dict(FIXED_TRAINING),
        "per_epoch": per_epoch,
        "score": final["val_mean_auroc"],   # final-epoch pooled-val mean AUROC (fixed horizon)
        "final_val_auroc": final["val_auroc"],
        "total_seconds": time.time() - t_start,
        "device": device_label(device),
        "torch_version": torch.__version__,
        "n_params": n_params,
        "limit_train": limit_train,
        **({"coach_actions": coach_actions, "stopped_early": stopped_early,
            "epochs_run": len(per_epoch)} if coach is not None else {}),
    }


def format_epoch(rec: dict) -> str:
    return (f"  ep{rec['epoch']} loss {rec['train_loss']:.4f}/{rec['val_loss']:.4f} "
            f"valAUROC {rec['val_mean_auroc']:.4f} (open {rec['val_open_mean_auroc']:.4f} "
            f"guarded {rec['val_guarded_mean_auroc']:.4f}) gapAUROC {rec['gap_auroc']:+.3f} "
            f"{rec['epoch_seconds']:.1f}s")


def _self_test() -> None:
    import tempfile

    device = pick_device("auto")
    bundle = load_bundle(128, device)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.npz")
        res = train_trial(DEFAULT_CONFIG, arch="cnn4", image_size=128, seed=1, bundle=bundle, device=device,
                          epochs=1, limit_train=512, sealed_path=path, log=lambda r: print(format_epoch(r)))
        json.dumps(res)
        for k in ("config", "config_issues", "arch", "image_size", "seed", "epochs", "fixed_training", "per_epoch",
                  "score", "total_seconds", "device", "torch_version", "n_params", "limit_train"):
            assert k in res, k
        for k in ("epoch", "lr_end", "train_loss", "val_loss", "val_auroc", "val_mean_auroc", "val_open_mean_auroc",
                  "val_guarded_mean_auroc", "train_eval_loss", "train_eval_mean_auroc", "gap_auroc", "gap_loss",
                  "epoch_seconds"):
            assert k in res["per_epoch"][0], k
        z = np.load(path)
        assert set(z.files) == {"audit_idx", "audit_prob", "official_valid_idx", "official_valid_prob"}, z.files
        assert z["audit_prob"].dtype == np.float16 and z["audit_prob"].shape == (5001, 5)
        assert z["official_valid_prob"].shape == (202, 5)
        assert z["audit_idx"].shape == (5001,) and z["official_valid_idx"].shape == (202,)
        # same seed -> same result (determinism on this device, up to float noise)
        res2 = train_trial(DEFAULT_CONFIG, arch="cnn4", image_size=128, seed=1, bundle=bundle, device=device,
                           epochs=1, limit_train=512)
        print(f"repeat score diff: {abs(res['score'] - res2['score']):.2e}")
    print(f"src.train self-test passed on {res['device']}")


if __name__ == "__main__":
    _self_test()
