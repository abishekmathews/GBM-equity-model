"""Tests for the ML extension (offline, synthetic, fast).

Covers feature lag/no-lookahead, cross-sectional normalisation, and the
walk-forward predictor's wiring. The no-lookahead guard: on a pure-noise panel
the OOS predictions must NOT correlate with the label (a leak would make noise
look predictable).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.features import (
    FEATURE_NAMES,
    build_panel,
    compute_feature_frames,
    cross_sectional_normalize,
    forward_label,
)
from src.ml.model import model_params, walk_forward_predict
from src.validation.splitter import walk_forward_splits


def _prices(n=80, k=12, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    cols = [f"S{i}" for i in range(k)]
    steps = rng.normal(0.01, 0.05, (n, k))
    prices = pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), index=idx, columns=cols)
    dv = pd.DataFrame(1e6 * (1 + rng.random((n, k))), index=idx, columns=cols)
    return prices, dv


def test_forward_label_is_next_month_return():
    prices, _ = _prices()
    lab = forward_label(prices)
    ret = prices.pct_change()
    # label at t equals the return realised in t+1.
    assert np.isclose(lab.iloc[5]["S0"], ret.iloc[6]["S0"])
    assert lab.iloc[-1].isna().all()  # last month has no forward return


def test_feature_does_not_use_future():
    prices, dv = _prices()
    t0 = 40
    bumped = prices.copy()
    bumped.iloc[t0 + 1] *= 3.0  # change a FUTURE price
    f_base = compute_feature_frames(prices, dv)
    f_bump = compute_feature_frames(bumped, dv)
    for name in ["mom_12_1", "mom_6_1", "vol_12", "ltr"]:
        # feature value at t0 must be unaffected by a price change at t0+1.
        a, b = f_base[name].iloc[t0]["S0"], f_bump[name].iloc[t0]["S0"]
        assert (a == b) or (np.isnan(a) and np.isnan(b))


def test_cross_sectional_normalize_range():
    df = pd.DataFrame({"A": [1.0, 5], "B": [2.0, 6], "C": [3.0, 7], "D": [4.0, 8]})
    norm = cross_sectional_normalize(df)
    assert norm.to_numpy().min() >= -0.5 and norm.to_numpy().max() <= 0.5
    # highest value in a row maps to the top rank.
    assert norm.iloc[0].idxmax() == "D"


def test_build_panel_has_clean_columns_and_no_nan():
    prices, dv = _prices(n=80, k=12)
    idx = prices.index
    membership = pd.DataFrame(
        {"date": np.repeat(idx, prices.shape[1]),
         "ticker": list(prices.columns) * len(idx)}
    )
    panel = build_panel(prices, dv, membership)
    assert list(panel.columns) == ["date", "ticker", *FEATURE_NAMES, "fwd_ret"]
    assert panel[FEATURE_NAMES + ["fwd_ret"]].notna().all().all()


def _signal_panel(n_dates=120, k=40, signal_strength=0.0, seed=1):
    """Synthetic ML panel where fwd_ret = strength * feat0 + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n_dates, freq="ME")
    rows = []
    for d in dates:
        feats = rng.normal(0, 1, (k, len(FEATURE_NAMES)))
        noise = rng.normal(0, 0.05, k)
        fwd = signal_strength * feats[:, 0] + noise
        for j in range(k):
            rows.append((d, f"S{j}", *feats[j], fwd[j]))
    return pd.DataFrame(rows, columns=["date", "ticker", *FEATURE_NAMES, "fwd_ret"]), dates


def test_predictor_learns_real_signal():
    panel, dates = _signal_panel(signal_strength=0.20, seed=2)
    splits = walk_forward_splits(len(dates), initial_train=48, test_size=12,
                                 embargo=1, label_span=1)
    params = model_params(0) | {"max_iter": 60}
    preds = walk_forward_predict(panel, dates, splits, params)
    merged = preds.merge(panel[["date", "ticker", "fwd_ret"]], on=["date", "ticker"])
    corr = merged["pred"].corr(merged["fwd_ret"])
    assert corr > 0.15  # OOS predictions track the real forward return


def test_predictor_finds_nothing_in_noise():
    panel, dates = _signal_panel(signal_strength=0.0, seed=4)  # pure noise
    splits = walk_forward_splits(len(dates), initial_train=48, test_size=12,
                                 embargo=1, label_span=1)
    params = model_params(0) | {"max_iter": 60}
    preds = walk_forward_predict(panel, dates, splits, params)
    merged = preds.merge(panel[["date", "ticker", "fwd_ret"]], on=["date", "ticker"])
    corr = merged["pred"].corr(merged["fwd_ret"])
    assert abs(corr) < 0.06  # no leak -> no spurious OOS predictability
