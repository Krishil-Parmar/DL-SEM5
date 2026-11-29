"""Hard US$ cap on LLM API spend (project cap: US$30, set in src/config.py).

Every LLM call must go through a CostTracker:
    tracker = CostTracker(cap_usd=API_BUDGET_USD, log_path=PATHS.logs / "api_costs" / "A2_opus_tuner_run0.csv",
                          shared_glob=str(PATHS.logs / "api_costs" / "*.csv"))
    tracker.check_before(estimate_usd(model, est_in, est_out))   # raises BudgetExceeded BEFORE an unaffordable call
    ... make the call ...
    tracker.add(model, usage.input_tokens, usage.output_tokens, cache_read_tokens=..., cache_write_tokens=..., tag="A2/run1/trial5")

Parallel processes (the Colab launcher runs up to 3 tuning runs at once) each append to their OWN csv, and with
`shared_glob` every check re-reads ALL matching csv files, so the cap is enforced on the project total, not per
process. The tracker reloads the CSVs on start, so the cap holds across sessions and team members (commit the CSVs).
Run `python -m src.budget` for a self-test.
"""
from __future__ import annotations

import csv
import glob
from datetime import datetime, timezone
from pathlib import Path

# $ per million tokens: (input, output, cache_read). Cache writes are billed at CACHE_WRITE_MULTIPLIER x input.
# First-party Anthropic prices verified 2026-11-28. Amazon Bedrock geo inference profiles (us./eu./au.) are priced
# ~10% above first-party ($4.40/$22 per MTok for Opus 5.5 per third-party calculators, AU cache write $5.50 = 1.25 x
# 4.40); the AU rate itself is ASSUMED equal to the US/EU rate - verify on the AWS Bedrock pricing page.
PRICES = {
    # first-party Claude API
    "claude-haiku-5-5": (0.10, 0.50, 0.005),          # cache-read price ASSUMED (~5% of input) - verify
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    # Amazon Bedrock (decision D20): geo profiles +10% (ASSUMED for au.), base/global ids priced conservatively alike
    "au.anthropic.claude-opus-5-5": (4.40, 22.00, 0.22),
    "global.anthropic.claude-opus-5-5": (4.40, 22.00, 0.22),
    "anthropic.claude-opus-5-5": (4.40, 22.00, 0.22),
    "au.anthropic.claude-sonnet-5-5": (2.20, 11.00, 0.11),
    # Claude 4 series (decision D20: the unibucks account uses 4-series models). First-party Opus 4.x = $5/$25,
    # Sonnet 4.x = $3/$15, cache read = 10% of input. Bedrock geo/global profiles priced at +10% (conservative).
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "au.anthropic.claude-opus-4-8": (5.50, 27.50, 0.55),
    "global.anthropic.claude-opus-4-8": (5.50, 27.50, 0.55),
    "au.anthropic.claude-opus-4-7": (5.50, 27.50, 0.55),
    "global.anthropic.claude-opus-4-7": (5.50, 27.50, 0.55),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
    "au.anthropic.claude-sonnet-4-6": (3.30, 16.50, 0.33),     # the A2 model (D20); AU rate ASSUMED +10%
    "global.anthropic.claude-sonnet-4-6": (3.30, 16.50, 0.33),
    "au.anthropic.claude-sonnet-4-5-20250929-v1:0": (3.30, 16.50, 0.33),
}
CACHE_WRITE_MULTIPLIER = 1.25


class BudgetExceeded(RuntimeError):
    pass


def estimate_usd(model: str, input_tokens: int, output_tokens: int,
                 cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    p_in, p_out, p_cache = PRICES[model]
    return (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_read_tokens * p_cache
        + cache_write_tokens * p_in * CACHE_WRITE_MULTIPLIER
    ) / 1e6


def _sum_csv(path: Path) -> float:
    try:
        with Path(path).open() as f:
            return sum(float(r["usd"]) for r in csv.DictReader(f) if r.get("usd"))
    except FileNotFoundError:
        return 0.0


class CostTracker:
    FIELDS = ["utc", "model", "tag", "input_tokens", "output_tokens", "cache_read_tokens",
              "cache_write_tokens", "usd", "cumulative_usd"]

    def __init__(self, cap_usd: float, log_path: Path, shared_glob: str | None = None):
        self.cap = float(cap_usd)
        self.log_path = Path(log_path)
        self.shared_glob = shared_glob
        self.spent = self._total()

    def _total(self) -> float:
        """Project-wide spend: all csv files matching shared_glob (always including our own log), else own log."""
        if not self.shared_glob:
            return _sum_csv(self.log_path)
        files = {Path(p).resolve() for p in glob.glob(self.shared_glob)}
        files.add(self.log_path.resolve())
        return sum(_sum_csv(p) for p in files)

    @property
    def remaining(self) -> float:
        return self.cap - self.spent

    def check_before(self, estimated_usd: float) -> None:
        self.spent = self._total()          # re-read: other processes may have spent since we last looked
        if self.spent + estimated_usd > self.cap:
            raise BudgetExceeded(
                f"call would bring spend to ${self.spent + estimated_usd:.2f} > cap ${self.cap:.2f}; ask the humans"
            )

    def add(self, model: str, input_tokens: int, output_tokens: int,
            cache_read_tokens: int = 0, cache_write_tokens: int = 0, tag: str = "") -> float:
        usd = estimate_usd(model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new:
                w.writeheader()
            self.spent = self._total() + usd
            w.writerow({
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model, "tag": tag,
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens, "cache_write_tokens": cache_write_tokens,
                "usd": f"{usd:.6f}", "cumulative_usd": f"{self.spent:.6f}",
            })
        if self.spent > self.cap:
            raise BudgetExceeded(f"spend ${self.spent:.2f} exceeded cap ${self.cap:.2f}; stop and ask the humans")
        return usd


def _self_test() -> None:
    import tempfile

    assert abs(estimate_usd("claude-opus-5-5", 1_000_000, 0) - 4.0) < 1e-9
    assert abs(estimate_usd("claude-haiku-5-5", 0, 1_000_000) - 0.5) < 1e-9
    assert abs(estimate_usd("au.anthropic.claude-opus-5-5", 1_000_000, 1_000_000) - 26.4) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "costs.csv"
        t = CostTracker(cap_usd=1.0, log_path=log)
        t.add("claude-opus-5-5", 50_000, 10_000, tag="test")          # $0.40
        assert abs(t.spent - 0.40) < 1e-9
        assert abs(CostTracker(1.0, log).spent - 0.40) < 1e-6           # persists across sessions
        try:
            t.check_before(0.70)
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("check_before should block")
        # shared cap across parallel processes: two logs in one folder share one cap
        shared = str(Path(d) / "shared" / "*.csv")
        a = CostTracker(1.0, Path(d) / "shared" / "run0.csv", shared_glob=shared)
        b = CostTracker(1.0, Path(d) / "shared" / "run1.csv", shared_glob=shared)
        a.add("claude-opus-5-5", 100_000, 0, tag="a")                    # $0.40
        b.add("claude-opus-5-5", 100_000, 0, tag="b")                    # $0.40 -> total 0.80
        try:
            a.check_before(0.30)                                         # 0.80 + 0.30 > 1.0 although a spent 0.40
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("shared cap should block")
        assert abs(CostTracker(1.0, Path(d) / "shared" / "run2.csv", shared_glob=shared).spent - 0.80) < 1e-6
    print("src.budget self-test passed")


if __name__ == "__main__":
    _self_test()
