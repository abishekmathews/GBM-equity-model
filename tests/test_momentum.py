"""Tests for the 12-1 momentum signal and decile ranking.

The headline guard is the skip / no-lookahead test: month ``t``'s own price
must not enter signal_t (the skip excludes the contemporaneous month), and it
must enter the *next* month's signal (data still flows, just lagged).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signal.momentum import (
    assign_buckets,
    mask_to_membership,
    momentum_signal,
)


def _prices(n: int = 24, cols=("AAA",)) -> pd.DataFrame:
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    return pd.DataFrame(100.0, index=idx, columns=list(cols))


def test_signal_value_matches_definition():
    # Constant 2% monthly growth -> 12-1 momentum is (1.02**12 - 1) everywhere
    # there is enough history.
    idx = pd.date_range("2000-01-31", periods=20, freq="ME")
    prices = pd.DataFrame(
        {"AAA": 100.0 * (1.02 ** np.arange(20))}, index=idx
    )
    sig = momentum_signal(prices, lookback=12, skip=1)
    expected = 1.02 ** 12 - 1
    # First valid row is at index skip+lookback = 13.
    assert np.isnan(sig["AAA"].iloc[12])
    assert np.isclose(sig["AAA"].iloc[13], expected)
    assert np.isclose(sig["AAA"].iloc[-1], expected)


def test_signal_equals_explicit_ratio():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=30, freq="ME")
    prices = pd.DataFrame({"AAA": 100 + rng.normal(0, 5, 30).cumsum()}, index=idx)
    sig = momentum_signal(prices, lookback=12, skip=1)
    t = 20
    manual = prices["AAA"].iloc[t - 1] / prices["AAA"].iloc[t - 13] - 1
    assert np.isclose(sig["AAA"].iloc[t], manual)


def test_skip_excludes_contemporaneous_month():
    # Two series identical except a spike in exactly one month t0.
    base = _prices(24)
    t0 = 15
    bumped = base.copy()
    bumped.iloc[t0, 0] = 500.0  # huge spike, month t0 only

    sig_base = momentum_signal(base, lookback=12, skip=1)
    sig_bump = momentum_signal(bumped, lookback=12, skip=1)

    # signal_t0 must be UNCHANGED: month t0's own price is skipped.
    assert sig_base["AAA"].iloc[t0] == sig_bump["AAA"].iloc[t0] or (
        np.isnan(sig_base["AAA"].iloc[t0]) and np.isnan(sig_bump["AAA"].iloc[t0])
    )
    # signal_{t0+1} MUST change: P[t0] enters as the t-skip term next month.
    assert sig_base["AAA"].iloc[t0 + 1] != sig_bump["AAA"].iloc[t0 + 1]


def test_buckets_high_momentum_gets_top_bucket():
    idx = pd.date_range("2000-01-31", periods=1, freq="ME")
    # 10 names with strictly increasing signal.
    signal = pd.DataFrame(
        {f"T{i}": [float(i)] for i in range(10)}, index=idx
    )
    buckets = assign_buckets(signal, n_buckets=10)
    assert buckets.iloc[0]["T9"] == 10  # highest signal -> top bucket
    assert buckets.iloc[0]["T0"] == 1   # lowest signal -> bottom bucket


def test_buckets_too_few_names_is_nan_row():
    idx = pd.date_range("2000-01-31", periods=1, freq="ME")
    signal = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [np.nan]}, index=idx)
    buckets = assign_buckets(signal, n_buckets=10)  # need >=10 names
    assert buckets.iloc[0].isna().all()


def test_membership_mask_blanks_non_members():
    idx = pd.date_range("2000-01-31", periods=2, freq="ME")
    signal = pd.DataFrame({"AAA": [0.1, 0.2], "BBB": [0.3, 0.4]}, index=idx)
    # AAA member both months; BBB only the second month.
    membership = pd.DataFrame(
        {"date": [idx[0], idx[1], idx[1]], "ticker": ["AAA", "AAA", "BBB"]}
    )
    masked = mask_to_membership(signal, membership)
    assert not np.isnan(masked.loc[idx[0], "AAA"])
    assert np.isnan(masked.loc[idx[0], "BBB"])   # not a member yet
    assert not np.isnan(masked.loc[idx[1], "BBB"])
