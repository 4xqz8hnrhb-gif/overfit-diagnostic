"""Generate a demo daily returns CSV for Overfit Diagnostic v1."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20260625)
    n = 756
    dates = pd.bdate_range("2023-01-02", periods=n)
    market = rng.normal(0.00025, 0.009, n)
    alpha = np.r_[rng.normal(0.00055, 0.006, n // 2), rng.normal(0.00008, 0.008, n - n // 2)]
    strategy = 0.35 * market + alpha
    variant_fast = strategy + rng.normal(0, 0.003, n)
    variant_slow = pd.Series(strategy).rolling(5, min_periods=1).mean().values + rng.normal(0, 0.0025, n)
    variant_overfit = np.r_[rng.normal(0.0012, 0.004, n // 2), rng.normal(-0.00035, 0.010, n - n // 2)]

    df = pd.DataFrame(
        {
            "date": dates,
            "strategy": strategy,
            "variant_fast": variant_fast,
            "variant_slow": variant_slow,
            "variant_overfit": variant_overfit,
        }
    )
    out = Path(__file__).resolve().parent / "sample" / "sample_strategy_returns.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
