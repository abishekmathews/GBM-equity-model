"""12-1 cross-sectional momentum signal and decile ranking.

Signal
------
At month-end ``t`` the 12-1 momentum is the cumulative return over the prior
``lookback`` months, skipping the most recent ``skip`` month(s) (which carries
short-term reversal). With monthly prices:

    signal_t = P[t - skip] / P[t - skip - lookback] - 1

The default (lookback=12, skip=1) gives the classic 12-1: the return from
month-end ``t-13`` to month-end ``t-1``.

Lag / no-lookahead convention
-----------------------------
Row ``t`` of the signal references only prices at ``t - skip`` and earlier, i.e.
strictly before month ``t``'s own return. The contemporaneous month is excluded
by construction (the skip), so forming the signal at ``t`` uses no information
unavailable at ``t``. Membership is applied as of ``t`` (point-in-time).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple monthly returns from a month-end price panel (forward-fill free)."""
    return prices.pct_change()


def momentum_signal(
    prices: pd.DataFrame,
    lookback: int,
    skip: int,
) -> pd.DataFrame:
    """Compute the (lookback)-(skip) momentum signal for a price panel.

    Returns a DataFrame the same shape as ``prices``; row ``t`` uses only prices
    at ``t - skip`` and earlier (no lookahead).
    """
    past = prices.shift(skip)
    base = prices.shift(skip + lookback)
    return past / base - 1.0


def mask_to_membership(
    signal: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """Blank out signal values for names not in the index at that month-end.

    ``membership`` is the long [date, ticker] point-in-time panel. The signal is
    computed from full price history, then restricted to point-in-time members.
    """
    mask = (
        membership.assign(_in=True)
        .pivot(index="date", columns="ticker", values="_in")
        .reindex(index=signal.index, columns=signal.columns)
        .fillna(False)
    )
    return signal.where(mask)


def assign_buckets(
    signal: pd.DataFrame,
    n_buckets: int,
    min_names: int | None = None,
) -> pd.DataFrame:
    """Rank each month's valid signals cross-sectionally into ``n_buckets``.

    Bucket ``n_buckets`` = highest momentum (long leg); bucket ``1`` = lowest
    (short leg). NaN where the signal is NaN. Months with fewer than
    ``min_names`` valid signals (default ``n_buckets``) get an all-NaN row,
    since deciles aren't meaningful with too few names.
    """
    min_names = min_names or n_buckets
    ranks = signal.rank(axis=1, method="first", pct=True)
    buckets = np.ceil(ranks * n_buckets).clip(upper=n_buckets)
    too_few = signal.notna().sum(axis=1) < min_names
    buckets.loc[too_few] = np.nan
    return buckets


def build(config_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end: load prices + membership, compute signal and buckets, persist.

    Writes ``signal.csv`` and ``buckets.csv`` to the processed dir; returns
    (signal, buckets).
    """
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    sig_cfg = cfg["signal"]

    prices = pd.read_csv(proc_dir / "prices_monthly.csv", index_col=0, parse_dates=True)
    membership = pd.read_csv(proc_dir / "membership.csv", parse_dates=["date"])

    raw = momentum_signal(prices, sig_cfg["lookback_months"], sig_cfg["skip_months"])
    signal = mask_to_membership(raw, membership)
    buckets = assign_buckets(signal, sig_cfg["n_buckets"])

    signal.to_csv(proc_dir / "signal.csv")
    buckets.to_csv(proc_dir / "buckets.csv")
    return signal, buckets


if __name__ == "__main__":
    cfg = load_config()
    n_b = cfg["signal"]["n_buckets"]
    long_b, short_b = cfg["backtest"]["long_bucket"], cfg["backtest"]["short_bucket"]
    signal, buckets = build()

    formed = buckets.notna().any(axis=1)
    valid_months = buckets.index[formed]
    names_per_month = signal.notna().sum(axis=1)[formed]
    long_counts = (buckets == long_b).sum(axis=1)[formed]
    short_counts = (buckets == short_b).sum(axis=1)[formed]
    print(f"Signal: {cfg['signal']['lookback_months']}-"
          f"{cfg['signal']['skip_months']} momentum, {n_b} buckets")
    print(f"  months with a formed portfolio: {formed.sum()} "
          f"({valid_months.min().date()} -> {valid_months.max().date()})")
    print(f"  valid names / month: min={int(names_per_month.min())} "
          f"max={int(names_per_month.max())} median={int(names_per_month.median())}")
    print(f"  long leg (bucket {long_b}) size: median {int(long_counts.median())}")
    print(f"  short leg (bucket {short_b}) size: median {int(short_counts.median())}")
