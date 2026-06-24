"""Multiple-testing correction -- demolition layer 5.

Even one strategy's Sharpe can look good by luck; if many were tried, the best
is biased upward. We report:

* **PSR** (Probabilistic Sharpe Ratio, Bailey & Lopez de Prado): the probability
  the true Sharpe exceeds a benchmark, accounting for sample length, skew and
  kurtosis of returns.
* **DSR** (Deflated Sharpe Ratio): PSR against the *expected maximum* Sharpe
  under ``n_trials`` independent attempts -- i.e. the bar a result must clear to
  be more than the luckiest of many tries.

This project pre-registers a single specification (``n_trials = 1``), so the
deflation is minimal and DSR reduces to PSR against zero; the function supports
``n_trials > 1`` for honesty if a search is ever run. All Sharpe values here are
per-period (monthly), not annualised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def period_sharpe(returns: pd.Series) -> float:
    """Per-period (not annualised) Sharpe estimate."""
    r = returns.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    sr_benchmark: float = 0.0,
) -> float:
    """P(true per-period Sharpe > sr_benchmark) given the observed sample.

    Uses the skew/kurtosis-adjusted estimator of Bailey & Lopez de Prado.
    """
    r = returns.dropna()
    t = len(r)
    sr = period_sharpe(r)
    if not np.isfinite(sr) or t < 3:
        return float("nan")
    skew = float(r.skew())
    kurt = float(r.kurtosis()) + 3.0  # pandas gives excess kurtosis; want Pearson
    denom = np.sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2)
    z = (sr - sr_benchmark) * np.sqrt(t - 1) / denom
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Expected maximum per-period Sharpe across ``n_trials`` independent tries.

    ``var_trials`` is the variance of the Sharpe estimates across trials. With a
    single trial there is no selection, so the benchmark is 0.
    """
    if n_trials <= 1:
        return 0.0
    sigma = np.sqrt(var_trials)
    q1 = norm.ppf(1.0 - 1.0 / n_trials)
    q2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sigma * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int = 1,
    var_trials: float = 0.0,
) -> float:
    """PSR against the expected-max-Sharpe benchmark for ``n_trials`` attempts."""
    sr0 = expected_max_sharpe(n_trials, var_trials)
    return probabilistic_sharpe_ratio(returns, sr_benchmark=sr0)
