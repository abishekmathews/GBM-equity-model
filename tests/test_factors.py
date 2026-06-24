"""Tests for the factor regression (offline / synthetic).

Builds a return series with a KNOWN alpha and known factor loadings, then checks
the regression recovers them. No network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.factors import factor_regression


def test_recovers_known_alpha_and_betas():
    rng = np.random.default_rng(1)
    n = 240
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    mkt = rng.normal(0.005, 0.04, n)
    mom = rng.normal(0.003, 0.05, n)
    factors = pd.DataFrame({"Mkt-RF": mkt, "MOM": mom}, index=idx)

    true_alpha, b_mkt, b_mom = 0.004, 0.2, 1.1
    noise = rng.normal(0, 0.001, n)
    strat = pd.Series(true_alpha + b_mkt * mkt + b_mom * mom + noise, index=idx)

    res = factor_regression(strat, factors, ["Mkt-RF", "MOM"], hac_lags=3)
    assert abs(res["alpha_monthly"] - true_alpha) < 5e-4
    assert abs(res["betas"]["Mkt-RF"] - b_mkt) < 0.02
    assert abs(res["betas"]["MOM"] - b_mom) < 0.02
    assert res["alpha_tstat"] > 3            # clear, significant alpha
    assert res["r_squared"] > 0.99           # near-perfect by construction


def test_zero_alpha_is_insignificant():
    rng = np.random.default_rng(2)
    n = 240
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    mom = rng.normal(0.003, 0.05, n)
    factors = pd.DataFrame({"MOM": mom}, index=idx)
    # Pure momentum exposure, NO alpha -> "just momentum".
    strat = pd.Series(1.0 * mom + rng.normal(0, 0.002, n), index=idx)
    res = factor_regression(strat, factors, ["MOM"], hac_lags=3)
    assert abs(res["alpha_tstat"]) < 2       # alpha indistinguishable from 0
    assert abs(res["betas"]["MOM"] - 1.0) < 0.02
