"""Unseal the audit + official_valid predictions and evaluate the tuner comparison, exactly as pre-registered.

Refuses to run unless the pre-registration (docs/07_PREREGISTRATION.md) is marked Frozen AND every core run is complete
(C1_random, C2_tpe, A2_llm_tuner x 6 runs x 12 trials). It is the ONLY code that opens `sealed/*.npz`.

Selection (frozen, same for every arm): each run's selected trial = best final-epoch pooled-val mean AUROC
(ties -> earliest; failed trials never selected). Its sealed predictions are scored on:
  - audit (5,001 images, CheXpert-labeller labels, uncertain -> 0)       -> PRIMARY
  - official_valid (202 images, radiologist labels)                      -> clinical confirmation (secondary)
Primary test: paired A2 - C2 over runs 0-5 (two-sided exact Wilcoxon, alpha 0.05; 95% CI = percentile bootstrap over
the 6 paired differences, 10,000 resamples, seed 0). Evaluation noise: patient-cluster bootstrap of the audit split
(BOOTSTRAP_RESAMPLES, seed 0), reported separately. Secondary (Holm across the three): A2 vs C1 audit AUROC,
optimism gap A2 vs C2, official_valid AUROC A2 vs C2.
Amendment 1 (exploratory arms A5 hybrid, A3 coach): each is included with every COMPLETE run present at unseal time
(minimum 3), compared on the runs it shares with its reference arm (A5 vs C2, A3 vs A2), and Holm-corrected together
with the three secondary tests. Anytime curves use the validation-selected incumbent.

    python scripts/unseal_and_evaluate.py               # official (after the freeze and all runs)
    python scripts/unseal_and_evaluate.py --self-test   # synthetic data in a temp folder; opens no real sealed file
Writes outputs/tables/{headline,e2_runs,e2_arms,e2_tests,e2_anytime}.csv and outputs/figures/e2_*.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BOOTSTRAP_RESAMPLES, PATHS, REPEATS, REPO_ROOT, TRIALS_PER_RUN  # noqa: E402
from src.labels import COMPETITION_TASKS, apply_uncertainty_policy  # noqa: E402

ARMS = ("C1_random", "C2_tpe", "A2_llm_tuner")                  # core: all REPEATS runs required
EXPLORATORY = {"A5_llm_tpe_hybrid": "C2_tpe", "A3_llm_coach": "A2_llm_tuner"}   # arm -> paired reference arm
MIN_EXPLORATORY_RUNS = 3
PRIMARY = ("A2_llm_tuner", "C2_tpe")
FROZEN_RE = re.compile(r"^- \[x\] \*\*Frozen\*\*", re.M)


# ---------------------------------------------------------------------------------------------------------------
def auroc_per_task(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    from sklearn.metrics import roc_auc_score

    out = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        yy = y[:, j] if w is None else y[w > 0, j]
        if len(np.unique(yy)) == 2:
            if w is None:
                out[j] = roc_auc_score(y[:, j], p[:, j])
            else:
                m = w > 0
                out[j] = roc_auc_score(y[m, j], p[m, j], sample_weight=w[m])
    return out


def mean_auroc(y, p, w=None) -> float:
    a = auroc_per_task(y, p, w)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def select_trial(scores: list) -> int | None:
    """1-based index of the best finite score, ties -> earliest (the frozen selection rule)."""
    best, best_s = None, -math.inf
    for i, s in enumerate(scores, 1):
        if s is not None and math.isfinite(s) and s > best_s:
            best, best_s = i, s
    return best


def complete_runs(tuning_dir: Path, arm: str, runs=range(REPEATS), n_trials=TRIALS_PER_RUN) -> list[int]:
    out = []
    for k in runs:
        try:
            r = json.loads((tuning_dir / arm / f"run{k}" / "run.json").read_text())
            if r["trials_done"] >= n_trials:
                out.append(k)
        except FileNotFoundError:
            pass
    return out


def check_preconditions(docs07: Path, tuning_dir: Path, arms=ARMS, runs=range(REPEATS), n_trials=TRIALS_PER_RUN):
    if not FROZEN_RE.search(docs07.read_text()):
        raise SystemExit(f"REFUSED: {docs07} is not marked '- [x] **Frozen**'. Freeze the protocol first.")
    missing = []
    for arm in arms:
        for k in runs:
            rj = tuning_dir / arm / f"run{k}" / "run.json"
            try:
                r = json.loads(rj.read_text())
                if r["trials_done"] < n_trials:
                    missing.append(f"{arm}/run{k} ({r['trials_done']}/{n_trials})")
            except FileNotFoundError:
                missing.append(f"{arm}/run{k} (no run.json)")
    if missing:
        raise SystemExit("REFUSED: core runs incomplete -> " + ", ".join(missing))


def load_run(tuning_dir: Path, arm: str, k: int, n_trials: int) -> dict:
    d = tuning_dir / arm / f"run{k}"
    trials = [json.loads((d / f"trial{t:02d}.json").read_text()) for t in range(1, n_trials + 1)]
    scores = [t["score"] for t in trials]
    sealed = [np.load(d / "sealed" / f"trial{t:02d}.npz") for t in range(1, n_trials + 1)]
    return {"arm": arm, "run": k, "scores": scores, "trials": trials, "sealed": sealed,
            "gpu_seconds": float(sum(t["total_seconds"] for t in trials))}


def evaluate(tuning_dir: Path, manifest: pd.DataFrame, costs_glob: str, out_tables: Path, out_figs: Path,
             runs=range(REPEATS), n_trials: int = TRIALS_PER_RUN, n_boot: int = BOOTSTRAP_RESAMPLES,
             make_figures: bool = True) -> dict:
    from scipy.stats import t as t_dist
    from scipy.stats import wilcoxon

    runs = list(runs)
    arm_runs = {arm: runs for arm in ARMS}
    for arm in EXPLORATORY:
        done = complete_runs(tuning_dir, arm, runs, n_trials)
        if len(done) >= MIN_EXPLORATORY_RUNS:
            arm_runs[arm] = done
    all_arms = list(arm_runs)
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)
    raw = manifest[COMPETITION_TASKS]

    def labels(idx):
        y, _ = apply_uncertainty_policy(raw.iloc[idx].reset_index(drop=True), "zeros")
        return y

    data = {arm: [load_run(tuning_dir, arm, k, n_trials) for k in arm_runs[arm]] for arm in all_arms}
    ref = data[ARMS[0]][0]["sealed"][0]
    a_idx, o_idx = ref["audit_idx"], ref["official_valid_idx"]
    y_a, y_o = labels(a_idx), labels(o_idx)
    for arm in all_arms:                               # every trial must score the same rows in the same order
        for r in data[arm]:
            for z in r["sealed"]:
                assert np.array_equal(z["audit_idx"], a_idx) and np.array_equal(z["official_valid_idx"], o_idx)

    # ---- per run: selected trial, audit / official AUROC, optimism, anytime curve ----
    rows, anytime = [], []
    for arm in all_arms:
        for r in data[arm]:
            sel = select_trial(r["scores"])
            pa = r["sealed"][sel - 1]["audit_prob"].astype(np.float32)
            po = r["sealed"][sel - 1]["official_valid_prob"].astype(np.float32)
            per_task = auroc_per_task(y_a, pa)
            audit = float(np.nanmean(per_task))
            row = {"arm": arm, "run": r["run"], "selected_trial": sel, "selected_val_auroc": r["scores"][sel - 1],
                   "audit_auroc": audit, "official_valid_auroc": mean_auroc(y_o, po),
                   "optimism_gap": r["scores"][sel - 1] - audit, "gpu_seconds": r["gpu_seconds"]}
            row.update({f"audit_{t}": v for t, v in zip(COMPETITION_TASKS, per_task)})
            rows.append(row)
            for t in range(1, n_trials + 1):           # incumbent after trial t, chosen by VALIDATION only
                inc = select_trial(r["scores"][:t])
                anytime.append({"arm": arm, "run": r["run"], "trial": t, "incumbent": inc,
                                "incumbent_val_auroc": r["scores"][inc - 1],
                                "incumbent_audit_auroc": mean_auroc(y_a, r["sealed"][inc - 1]["audit_prob"].astype(np.float32))})
    runs_df = pd.DataFrame(rows)
    any_df = pd.DataFrame(anytime)

    def by_arm(col, arm, only_runs=None):
        v = runs_df[runs_df.arm == arm]
        if only_runs is not None:
            v = v[v.run.isin(only_runs)]
        return v.sort_values("run")[col].to_numpy()

    # ---- paired tests across runs ----
    rng = np.random.default_rng(0)

    def paired(a, b, col):
        shared = sorted(set(arm_runs[a]) & set(arm_runs[b]))
        d = by_arm(col, a, shared) - by_arm(col, b, shared)
        n = len(d)
        boot = rng.choice(d, size=(10_000, n), replace=True).mean(axis=1)
        se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        tq = t_dist.ppf(0.975, n - 1) if n > 1 else float("nan")
        p = float(wilcoxon(d, alternative="two-sided", method="exact").pvalue) if np.any(d != 0) else 1.0
        return {"comparison": f"{a} - {b}", "metric": col, "n_runs": n, "mean_diff": float(d.mean()),
                "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                "t_ci_low": float(d.mean() - tq * se), "t_ci_high": float(d.mean() + tq * se),
                "wilcoxon_p": p, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                "diffs": " ".join(f"{x:+.4f}" for x in d)}

    primary = paired(PRIMARY[0], PRIMARY[1], "audit_auroc")
    primary["role"] = "PRIMARY"
    secondary = [paired("A2_llm_tuner", "C1_random", "audit_auroc"),
                 paired("A2_llm_tuner", "C2_tpe", "optimism_gap"),
                 paired("A2_llm_tuner", "C2_tpe", "official_valid_auroc")]
    secondary += [paired(arm, ref, "audit_auroc") for arm, ref in EXPLORATORY.items() if arm in arm_runs]
    ps = [s["wilcoxon_p"] for s in secondary]                       # Holm step-down
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    for s, a in zip(secondary, adj):
        s.update(role="exploratory arm (amendment 1)" if s["comparison"].split(" - ")[0] in EXPLORATORY
                 else "secondary (exploratory)", holm_p=a)
    tests_df = pd.DataFrame([primary] + secondary)

    # ---- evaluation noise: patient-cluster bootstrap of the audit split (same resample for every arm/run) ----
    patients = manifest.iloc[a_idx]["patient"].to_numpy()
    uniq, inv = np.unique(patients, return_inverse=True)
    sel_probs = {(row["arm"], row["run"]): data[row["arm"]][arm_runs[row["arm"]].index(row["run"])]["sealed"]
                 [row["selected_trial"] - 1]["audit_prob"].astype(np.float32) for row in rows}
    brng = np.random.default_rng(0)
    boot_arm = {arm: [] for arm in all_arms}
    for _ in range(n_boot):
        counts = np.bincount(brng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[inv].astype(np.float64)
        for arm in all_arms:
            boot_arm[arm].append(np.mean([mean_auroc(y_a, sel_probs[(arm, k)], w) for k in arm_runs[arm]]))
    arms_rows = []
    for arm in all_arms:
        b = np.array(boot_arm[arm])
        arms_rows.append({
            "arm": arm, "n_runs": len(arm_runs[arm]), "role": "core" if arm in ARMS else "exploratory",
            "selected_val_auroc_mean": by_arm("selected_val_auroc", arm).mean(),
            "audit_auroc_mean": by_arm("audit_auroc", arm).mean(), "audit_auroc_sd_runs": by_arm("audit_auroc", arm).std(ddof=1),
            "audit_auroc_patient_ci_low": float(np.percentile(b, 2.5)), "audit_auroc_patient_ci_high": float(np.percentile(b, 97.5)),
            "official_valid_auroc_mean": by_arm("official_valid_auroc", arm).mean(),
            "optimism_gap_mean": by_arm("optimism_gap", arm).mean(),
            "gpu_hours": by_arm("gpu_seconds", arm).sum() / 3600})
    arms_df = pd.DataFrame(arms_rows)
    db = np.array(boot_arm[PRIMARY[0]]) - np.array(boot_arm[PRIMARY[1]])

    # ---- API spend ----
    api_usd = 0.0
    for f in glob.glob(costs_glob):
        try:
            api_usd += float(pd.read_csv(f)["usd"].sum())
        except (KeyError, pd.errors.EmptyDataError):
            pass

    a2 = arms_df.set_index("arm")
    headline = {
        "a2_audit_auroc": a2.loc["A2_llm_tuner", "audit_auroc_mean"], "c2_audit_auroc": a2.loc["C2_tpe", "audit_auroc_mean"],
        "c1_audit_auroc": a2.loc["C1_random", "audit_auroc_mean"],
        "diff_mean": primary["mean_diff"], "diff_ci_low": primary["ci_low"], "diff_ci_high": primary["ci_high"],
        "wilcoxon_p": primary["wilcoxon_p"], "wins_a2": primary["wins"], "n_runs": primary["n_runs"],
        "diff_patient_ci_low": float(np.percentile(db, 2.5)), "diff_patient_ci_high": float(np.percentile(db, 97.5)),
        "a2_optimism_gap": a2.loc["A2_llm_tuner", "optimism_gap_mean"], "c2_optimism_gap": a2.loc["C2_tpe", "optimism_gap_mean"],
        "a2_official_valid_auroc": a2.loc["A2_llm_tuner", "official_valid_auroc_mean"],
        "c2_official_valid_auroc": a2.loc["C2_tpe", "official_valid_auroc_mean"],
        "api_usd_total": api_usd,
    }
    for arm, ref in EXPLORATORY.items():
        if arm in arm_runs:
            t = next(x for x in secondary if x["comparison"] == f"{arm} - {ref}")
            key = arm.split("_")[0].lower()
            headline.update({f"{key}_audit_auroc": a2.loc[arm, "audit_auroc_mean"], f"{key}_n_runs": len(arm_runs[arm]),
                             f"{key}_vs_ref_diff": t["mean_diff"], f"{key}_vs_ref_holm_p": t["holm_p"]})
    pd.DataFrame({"key": list(headline), "value": list(headline.values())}).to_csv(out_tables / "headline.csv", index=False)
    runs_df.to_csv(out_tables / "e2_runs.csv", index=False)
    arms_df.to_csv(out_tables / "e2_arms.csv", index=False)
    tests_df.to_csv(out_tables / "e2_tests.csv", index=False)
    any_df.to_csv(out_tables / "e2_anytime.csv", index=False)
    if make_figures:
        _figures(runs_df, any_df, arms_df, out_figs)
    return headline


def _figures(runs_df, any_df, arms_df, out_figs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"C1_random": "Random search", "C2_tpe": "Bayesian opt. (TPE)", "A2_llm_tuner": "LLM tuner",
             "A5_llm_tpe_hybrid": "LLM+TPE hybrid*", "A3_llm_coach": "LLM tuner+coach*"}
    colors = {"C1_random": "#0072B2", "C2_tpe": "#D55E00", "A2_llm_tuner": "#009E73",     # same as notebook
              "A5_llm_tpe_hybrid": "#CC79A7", "A3_llm_coach": "#E69F00"}
    arms = [a for a in names if a in set(runs_df.arm)]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, arm in enumerate(arms):
        v = runs_df[runs_df.arm == arm].sort_values("run")
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v.audit_auroc, color=colors[arm], alpha=0.7, s=28)
        r = arms_df.set_index("arm").loc[arm]
        ax.errorbar(i + 0.3, r.audit_auroc_mean, yerr=[[r.audit_auroc_mean - r.audit_auroc_patient_ci_low],
                    [r.audit_auroc_patient_ci_high - r.audit_auroc_mean]], fmt="o", color="black", capsize=4)
    for k in sorted(runs_df.run.unique()):                       # paired lines C2 -> A2
        v = runs_df[runs_df.run == k].set_index("arm")
        ax.plot([1, 2], [v.loc["C2_tpe", "audit_auroc"], v.loc["A2_llm_tuner", "audit_auroc"]], color="#bbb", lw=0.8, zorder=0)
    ax.set_xticks(range(len(arms)), [names[a] for a in arms])
    ax.set_ylabel("Audit mean AUROC (unseen patients)")
    ax.set_title("Selected config per run (dots), arm mean + patient-bootstrap 95% CI  (*exploratory)", fontsize=9)
    fig.tight_layout(); fig.savefig(out_figs / "e2_audit_auroc.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arm in arms:
        m = any_df[any_df.arm == arm].groupby("trial")["incumbent_audit_auroc"].mean()
        ax.plot(m.index, m.values, marker="o", ms=3, color=colors[arm], label=names[arm])
    ax.set_xlabel("Trials used"); ax.set_ylabel("Audit AUROC of validation-selected incumbent")
    ax.set_title("Anytime performance (mean over 6 runs)"); ax.legend()
    fig.tight_layout(); fig.savefig(out_figs / "e2_anytime.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, arm in enumerate(arms):
        v = runs_df[runs_df.arm == arm]
        ax.scatter(np.full(len(v), i), v.optimism_gap, color=colors[arm], alpha=0.7)
        ax.hlines(v.optimism_gap.mean(), i - 0.2, i + 0.2, color="black")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(len(arms)), [names[a] for a in arms])
    ax.set_ylabel("Optimism gap (val - audit AUROC)")
    ax.set_title("Did a tuner fool itself on the validation set?")
    fig.tight_layout(); fig.savefig(out_figs / "e2_optimism.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def _self_test() -> None:
    """Synthetic tuning folders in a temp dir -> full pipeline. Opens no real sealed file."""
    import tempfile

    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        n_a, n_o, n_tr, n_runs = 400, 60, 4, 6
        man = pd.DataFrame({"patient": [f"p{i // 2}" for i in range(n_a + n_o)],
                            "split": ["audit"] * n_a + ["official_valid"] * n_o})
        for t in COMPETITION_TASKS:
            man[t] = rng.choice([1.0, 0.0, -1.0, np.nan], size=len(man), p=[0.3, 0.4, 0.1, 0.2])
        a_idx, o_idx = np.arange(n_a), np.arange(n_a, n_a + n_o)
        y_all, _ = apply_uncertainty_policy(man[COMPETITION_TASKS], "zeros")
        quality = {"C1_random": 0.6, "C2_tpe": 0.7, "A2_llm_tuner": 0.9, "A5_llm_tpe_hybrid": 0.8, "A3_llm_coach": 0.9}
        n_runs_arm = {"A5_llm_tpe_hybrid": 4, "A3_llm_coach": 2}        # A5 included (>=3), A3 excluded (<3)
        for arm in (*ARMS, *EXPLORATORY):
            for k in range(n_runs_arm.get(arm, n_runs)):
                rd = d / "tuning" / arm / f"run{k}"
                (rd / "sealed").mkdir(parents=True)
                scores = list(rng.uniform(0.70, 0.75, n_tr))
                for t in range(1, n_tr + 1):
                    (rd / f"trial{t:02d}.json").write_text(json.dumps({"score": scores[t - 1], "total_seconds": 60.0}))
                    q = quality[arm] * (0.9 + 0.1 * t / n_tr)       # arms clearly separated: A2 always best
                    logit = 2 * q * (2 * y_all - 1) + rng.normal(0, 1.5, y_all.shape)   # noisy -> AUROC < 1
                    prob = (1 / (1 + np.exp(-logit))).astype(np.float16)
                    np.savez(rd / "sealed" / f"trial{t:02d}.npz", audit_idx=a_idx, audit_prob=prob[a_idx],
                             official_valid_idx=o_idx, official_valid_prob=prob[o_idx])
                (rd / "run.json").write_text(json.dumps({"trials_done": n_tr, "trials_planned": n_tr}))
        docs07 = d / "07.md"
        docs07.write_text("- [ ] **Frozen**\n")
        try:
            check_preconditions(docs07, d / "tuning", runs=range(n_runs), n_trials=n_tr)
        except SystemExit as e:
            assert "not marked" in str(e)
        else:
            raise AssertionError("must refuse when not frozen")
        docs07.write_text("- [x] **Frozen** — date: 2026-11-29\n")
        check_preconditions(docs07, d / "tuning", runs=range(n_runs), n_trials=n_tr)
        (d / "costs").mkdir()
        pd.DataFrame({"usd": [0.5, 0.25]}).to_csv(d / "costs" / "a.csv", index=False)
        h = evaluate(d / "tuning", man, str(d / "costs" / "*.csv"), d / "tables", d / "figs", runs=range(n_runs),
                     n_trials=n_tr, n_boot=50, make_figures=True)
        for k in ("a2_audit_auroc", "c2_audit_auroc", "diff_mean", "diff_ci_low", "diff_ci_high", "wilcoxon_p",
                  "a2_optimism_gap", "c2_optimism_gap", "api_usd_total"):
            assert k in h and h[k] == h[k], k
        assert h["a2_audit_auroc"] > h["c2_audit_auroc"] and h["diff_ci_low"] > 0 and abs(h["api_usd_total"] - 0.75) < 1e-9
        assert h["wilcoxon_p"] <= 0.0313 and h["wins_a2"] == 6
        tests = pd.read_csv(d / "tables" / "e2_tests.csv")
        assert tests.iloc[0]["role"] == "PRIMARY" and tests["holm_p"].iloc[1:].notna().all()
        assert "A5_llm_tpe_hybrid - C2_tpe" in set(tests.comparison) and not tests.comparison.str.contains("A3_").any()
        assert int(tests.set_index("comparison").loc["A5_llm_tpe_hybrid - C2_tpe", "n_runs"]) == 4
        assert "a5_audit_auroc" in h and "a3_audit_auroc" not in h and len(tests) == 5
        for f in ("e2_audit_auroc.png", "e2_anytime.png", "e2_optimism.png"):
            assert (d / "figs" / f).exists()
        assert select_trial([0.5, float("nan"), 0.7, 0.7]) == 3
    print("unseal_and_evaluate self-test passed (synthetic data only)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    docs07 = REPO_ROOT / "docs" / "07_PREREGISTRATION.md"
    check_preconditions(docs07, PATHS.tuning)
    manifest = pd.read_parquet(PATHS.interim / "subset_manifest.parquet")
    h = evaluate(PATHS.tuning, manifest, str(PATHS.logs / "api_costs" / "*.csv"), PATHS.tables, PATHS.figures)
    print(json.dumps(h, indent=2))
    print("\nNow tick 'Audit predictions unsealed' in the pre-registration with today's date.")


if __name__ == "__main__":
    main()
