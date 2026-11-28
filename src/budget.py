"""Hard US$ cap on LLM API spend (project cap: US$30, set in src/config.py).

Every LLM call must go through a CostTracker:
    tracker = CostTracker(cap_usd=API_BUDGET_USD, log_path=PATHS.logs / "api_costs.csv")
    tracker.check_before(estimate_usd(model, est_in, est_out))   # raises BudgetExceeded BEFORE an unaffordable call
    ... make the call ...
    tracker.add(model, usage.input_tokens, usage.output_tokens, cache_read_tokens=..., cache_write_tokens=..., tag="A2/run1/trial5")

The tracker reloads the CSV on start, so the cap holds across sessions and team members (commit the CSV).
Run `python -m src.budget` for a self-test.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

# $ per million tokens: (input, output, cache_read). Verified 2026-11-28 except where marked.
# Cache writes are billed at 1.25x input (5-minute cache) - conservative assumption, check the pricing page.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.005),   # cache-read price ASSUMED (~5% of input) - verify
    "claude-opus-5-5": (4.00, 20.00, 0.20),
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


class CostTracker:
    FIELDS = ["utc", "model", "tag", "input_tokens", "output_tokens", "cache_read_tokens",
              "cache_write_tokens", "usd", "cumulative_usd"]

    def __init__(self, cap_usd: float, log_path: Path):
        self.cap = float(cap_usd)
        self.log_path = Path(log_path)
        self.spent = 0.0
        if self.log_path.exists():
            with self.log_path.open() as f:
                self.spent = sum(float(r["usd"]) for r in csv.DictReader(f))

    @property
    def remaining(self) -> float:
        return self.cap - self.spent

    def check_before(self, estimated_usd: float) -> None:
        if self.spent + estimated_usd > self.cap:
            raise BudgetExceeded(
                f"call would bring spend to ${self.spent + estimated_usd:.2f} > cap ${self.cap:.2f}; ask the humans"
            )

    def add(self, model: str, input_tokens: int, output_tokens: int,
            cache_read_tokens: int = 0, cache_write_tokens: int = 0, tag: str = "") -> float:
        usd = estimate_usd(model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
        self.spent += usd
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new:
                w.writeheader()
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
    print("src.budget self-test passed")


if __name__ == "__main__":
    _self_test()
