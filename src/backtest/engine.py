"""The backtest engine: weights -> forward returns -> P&L and turnover.

No-lookahead / no-same-bar convention
-------------------------------------
Weights are formed from the signal at month-end ``t``. The return they earn is
the *forward* return over month ``t+1``. In panel terms, the P&L realised in
month ``m`` uses weights formed at ``m-1``::

    strat_return_m = sum_i  W[m-1, i] * R[m, i]

implemented as ``(W.shift(1) * R).sum(axis=1)``. The contemporaneous return
that produced the signal can never enter the P&L -- this is the same-bar guard
that :func:`tests.test_engine.test_no_same_bar_leakage` enforces.

Portfolio
---------
Long the top bucket, short the bottom bucket, equal-weighted within each leg,
dollar-neutral: long weights sum to +1, short weights to -1 (gross exposure 2,
net 0).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config


def compute_weights(
    buckets: pd.DataFrame,
    long_bucket: int,
    short_bucket: int,
) -> pd.DataFrame:
    """Equal-weighted, dollar-neutral weights from a bucket panel.

    Each row: long names (bucket == ``long_bucket``) share +1, short names
    (bucket == ``short_bucket``) share -1. Rows with an empty leg contribute 0
    on that side (no division by zero).
    """
    long_mask = (buckets == long_bucket).astype(float)
    short_mask = (buckets == short_bucket).astype(float)

    long_counts = long_mask.sum(axis=1)
    short_counts = short_mask.sum(axis=1)
    # Avoid 0/0 -> leave the leg empty (weights 0) when no names that month.
    long_w = long_mask.div(long_counts.where(long_counts > 0), axis=0).fillna(0.0)
    short_w = short_mask.div(short_counts.where(short_counts > 0), axis=0).fillna(0.0)
    return long_w - short_w


def strategy_returns(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Forward-aligned portfolio returns: month m uses weights from month m-1.

    ``asset_returns`` is the simple monthly return panel (return realised *in*
    each month). The shift enforces no same-bar leakage.
    """
    aligned = weights.shift(1)
    # Reindex to be safe if columns differ in order.
    common = aligned.columns.intersection(asset_returns.columns)
    pnl = (aligned[common] * asset_returns[common]).sum(axis=1, skipna=True)
    # Drop the leading month that has no prior-month weights.
    return pnl.iloc[1:]


def turnover(weights: pd.DataFrame) -> pd.Series:
    """One-way turnover at each rebalance: 0.5 * sum |w_t - w_{t-1}|.

    Ignores intra-month weight drift, which slightly *overstates* turnover --
    a conservative (cost-inflating) choice, appropriate for an honest backtest.
    Entering a fresh book has turnover 1.0 (the whole book is traded).
    """
    delta = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    return 0.5 * delta


def run_backtest(
    buckets: pd.DataFrame,
    prices: pd.DataFrame,
    long_bucket: int,
    short_bucket: int,
) -> pd.DataFrame:
    """Run the gross (pre-cost) backtest.

    Returns a DataFrame indexed by realisation month with columns
    ``gross_return`` and ``turnover`` (turnover is the one-way turnover of the
    rebalance that *formed* the position earning that month's return).
    """
    asset_returns = prices.pct_change()
    weights = compute_weights(buckets, long_bucket, short_bucket)

    gross = strategy_returns(weights, asset_returns).rename("gross_return")
    # Turnover is formed at t; align it to the month it earns (t+1).
    tno = turnover(weights).shift(1).rename("turnover")
    out = pd.concat([gross, tno], axis=1, sort=False).dropna(subset=["gross_return"])

    # Trim leading months before the first position was held (gross == 0 there),
    # so metrics reflect only the period the strategy was actually invested.
    held = weights.abs().sum(axis=1).shift(1).reindex(out.index).fillna(0.0) > 0
    return out.loc[held]


def build(config_path: str | Path | None = None) -> pd.DataFrame:
    """End-to-end gross backtest from persisted buckets + prices."""
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    bt = cfg["backtest"]

    buckets = pd.read_csv(proc_dir / "buckets.csv", index_col=0, parse_dates=True)
    prices = pd.read_csv(proc_dir / "prices_monthly.csv", index_col=0, parse_dates=True)

    result = run_backtest(buckets, prices, bt["long_bucket"], bt["short_bucket"])
    result.to_csv(proc_dir / "strategy_returns.csv")
    return result


if __name__ == "__main__":
    from src.analysis.metrics import summary

    result = build()
    g = result["gross_return"]
    s = summary(g)
    print("Gross, in-sample backtest (LAYER 1 of the demolition):")
    print(f"  span: {g.index.min().date()} -> {g.index.max().date()} "
          f"({s['n_periods']} months)")
    print(f"  ann. return : {s['ann_return']:+.2%}")
    print(f"  ann. vol    : {s['ann_vol']:.2%}")
    print(f"  Sharpe      : {s['sharpe']:.2f}   <- gross, in-sample (NOT the headline)")
    print(f"  max drawdown: {s['max_drawdown']:.2%}")
    print(f"  avg 1-way turnover/month: {result['turnover'].mean():.1%}")
