"""Tests for the backtest engine.

The mandatory test is test_no_same_bar_leakage: weights wired to perfectly
predict the SAME month's returns. If the engine leaked (used same-bar returns)
it would print an impossible Sharpe; the honest engine must instead apply last
month's weights to this month's returns -> no predictive power.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.metrics import sharpe
from src.backtest.engine import (
    compute_weights,
    strategy_returns,
    turnover,
)


def test_no_same_bar_leakage():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2000-01-31", periods=120, freq="ME")
    cols = [f"S{i}" for i in range(10)]
    R = pd.DataFrame(rng.normal(0, 0.05, (120, 10)), index=dates, columns=cols)

    # Weights that PERFECTLY predict the same month's return (cheat oracle):
    # +1 normalised on winners, -1 on losers, using THIS month's R.
    W = np.sign(R)
    W = W.div(W.abs().sum(axis=1), axis=0)  # normalise gross to 1

    strat = strategy_returns(W, R)                       # the engine
    cheat = (W * R).sum(axis=1).iloc[1:]                 # same-bar leak
    honest = (W.shift(1) * R).sum(axis=1).iloc[1:]       # correct alignment

    # Engine must equal the honest alignment, never the same-bar one.
    pd.testing.assert_series_equal(strat, honest, check_names=False)
    assert not np.allclose(strat.values, cheat.values)

    # The leak would be impossibly good; the honest engine has ~no edge.
    assert sharpe(cheat) > 8.0          # impossible -> proves the leak is large
    assert abs(sharpe(strat)) < 1.0     # no real predictive power


def test_forward_alignment_exact():
    dates = pd.date_range("2000-01-31", periods=4, freq="ME")
    W = pd.DataFrame(
        {"A": [1.0, 0.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0, 0.0]}, index=dates
    )
    R = pd.DataFrame(
        {"A": [0.10, 0.20, 0.30, 0.40], "B": [0.01, 0.02, 0.03, 0.04]}, index=dates
    )
    strat = strategy_returns(W, R)
    # Month 2 return uses month-1 weights (all in A) * month-2 A return = 0.20.
    assert np.isclose(strat.iloc[0], 0.20)   # 2000-02
    # Month 3 uses month-2 weights (all in B) * month-3 B return = 0.03.
    assert np.isclose(strat.iloc[1], 0.03)   # 2000-03


def test_weights_dollar_neutral_and_equal():
    dates = pd.date_range("2000-01-31", periods=1, freq="ME")
    # buckets: two longs (bucket 10), two shorts (bucket 1), one middle.
    buckets = pd.DataFrame(
        {"A": [10.0], "B": [10.0], "C": [1.0], "D": [1.0], "E": [5.0]}, index=dates
    )
    W = compute_weights(buckets, long_bucket=10, short_bucket=1)
    row = W.iloc[0]
    assert np.isclose(row[["A", "B"]].sum(), 1.0)    # long leg sums to +1
    assert np.isclose(row[["C", "D"]].sum(), -1.0)   # short leg sums to -1
    assert np.isclose(row.sum(), 0.0)                # dollar-neutral
    assert np.isclose(row["A"], 0.5) and np.isclose(row["C"], -0.5)  # equal weight
    assert row["E"] == 0.0                            # middle bucket not held


def test_turnover_entry_and_stable():
    dates = pd.date_range("2000-01-31", periods=3, freq="ME")
    buckets = pd.DataFrame(
        {"A": [10.0, 10.0, 10.0], "B": [1.0, 1.0, 1.0]}, index=dates
    )
    W = compute_weights(buckets, long_bucket=10, short_bucket=1)
    tno = turnover(W)
    assert np.isclose(tno.iloc[0], 1.0)   # entering the full book
    assert np.isclose(tno.iloc[1], 0.0)   # unchanged book -> no trading
    assert np.isclose(tno.iloc[2], 0.0)
