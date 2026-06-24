"""Tests for the PSR / deflated-Sharpe multiple-testing layer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.multiple_testing import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    period_sharpe,
)


def _series(mean, sd, n, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    return pd.Series(rng.normal(mean, sd, n), index=idx)


def test_psr_high_for_strong_positive_sharpe():
    s = _series(0.02, 0.02, 240)   # per-period Sharpe ~1.0, long sample
    psr = probabilistic_sharpe_ratio(s, 0.0)
    assert psr > 0.99


def test_psr_low_for_negative_sharpe():
    s = _series(-0.01, 0.04, 240)
    assert probabilistic_sharpe_ratio(s, 0.0) < 0.10


def test_psr_increases_with_sample_length():
    short = _series(0.01, 0.04, 36, seed=3)
    long = _series(0.01, 0.04, 360, seed=3)
    # Same DGP, more data -> more confident the Sharpe beats 0.
    assert probabilistic_sharpe_ratio(long, 0.0) > probabilistic_sharpe_ratio(short, 0.0)


def test_expected_max_sharpe_grows_with_trials():
    v = 0.01
    assert expected_max_sharpe(1, v) == 0.0
    assert expected_max_sharpe(50, v) > expected_max_sharpe(10, v) > 0.0


def test_deflation_makes_the_bar_harder():
    s = _series(0.01, 0.04, 240, seed=5)
    single = deflated_sharpe_ratio(s, n_trials=1)
    many = deflated_sharpe_ratio(s, n_trials=100, var_trials=0.01)
    # Having tried 100 specs, the same result is less convincing.
    assert many < single


def test_period_sharpe_matches_definition():
    s = _series(0.01, 0.05, 500, seed=7)
    assert np.isclose(period_sharpe(s), s.mean() / s.std(ddof=1))
