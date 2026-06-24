"""Tests for the transaction-cost model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.costs.model import apply_costs, net_returns_grid


def _series():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    gross = pd.Series([0.02, 0.01, -0.03], index=idx)
    turnover = pd.Series([1.0, 0.5, 0.25], index=idx)  # one-way
    return gross, turnover


def test_zero_cost_equals_gross():
    gross, turnover = _series()
    net = apply_costs(gross, turnover, 0.0)
    np.testing.assert_allclose(net.values, gross.values)


def test_cost_formula_exact():
    gross, turnover = _series()
    net = apply_costs(gross, turnover, 10.0)
    # cost = 10/1e4 * 2 * turnover = 0.002 * turnover
    expected = gross - 0.002 * turnover
    np.testing.assert_allclose(net.values, expected.values)


def test_higher_cost_is_monotonically_worse():
    gross, turnover = _series()
    totals = [apply_costs(gross, turnover, b).sum() for b in (0, 5, 10, 20)]
    assert totals[0] > totals[1] > totals[2] > totals[3]


def test_cost_scales_with_turnover():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    gross = pd.Series([0.0, 0.0], index=idx)
    turnover = pd.Series([1.0, 2.0], index=idx)
    net = apply_costs(gross, turnover, 10.0)
    # Twice the turnover -> twice the cost drag.
    assert np.isclose(net.iloc[1], 2 * net.iloc[0])


def test_grid_has_a_column_per_level():
    gross, turnover = _series()
    grid = net_returns_grid(gross, turnover, [0, 5, 10, 20])
    assert list(grid.columns) == ["0bps", "5bps", "10bps", "20bps"]
