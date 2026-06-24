"""Performance metrics for monthly return series.

All functions take a monthly return Series and annualise with ``periods=12``.
Sharpe uses the sample standard deviation (ddof=1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12


def ann_return(returns: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    """Annualised (geometric) return."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    growth = (1.0 + r).prod()
    years = len(r) / periods
    return float(growth ** (1.0 / years) - 1.0)


def ann_vol(returns: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    """Annualised volatility (sample std scaled by sqrt(periods))."""
    return float(returns.dropna().std(ddof=1) * np.sqrt(periods))


def sharpe(
    returns: pd.Series,
    rf: float = 0.0,
    periods: int = PERIODS_PER_YEAR,
) -> float:
    """Annualised Sharpe ratio. ``rf`` is a per-period risk-free rate."""
    excess = returns.dropna() - rf
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the cumulative return path (negative)."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    cum = (1.0 + r).cumprod()
    running_max = cum.cummax()
    return float((cum / running_max - 1.0).min())


def summary(returns: pd.Series, periods: int = PERIODS_PER_YEAR) -> dict[str, float]:
    """Bundle the headline metrics for a return series."""
    return {
        "ann_return": ann_return(returns, periods),
        "ann_vol": ann_vol(returns, periods),
        "sharpe": sharpe(returns, periods=periods),
        "max_drawdown": max_drawdown(returns),
        "n_periods": int(returns.dropna().shape[0]),
    }
