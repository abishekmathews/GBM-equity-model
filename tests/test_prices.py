"""Tests for the price layer's pure logic (no network).

Covers month-end resampling and the coverage computation that quantifies
residual survivorship.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.prices import compute_coverage, remove_price_spikes, to_month_end


def test_to_month_end_takes_last_close():
    idx = pd.date_range("2020-01-01", "2020-02-29", freq="D")
    daily = pd.DataFrame({"AAA": np.arange(len(idx), dtype=float)}, index=idx)
    monthly = to_month_end(daily)
    # Jan has 31 days (values 0..30) -> last is 30; month-end index is 2020-01-31.
    assert monthly.loc["2020-01-31", "AAA"] == 30.0
    assert list(monthly.index.day_name().unique())  # is month-end dates
    assert len(monthly) == 2


def test_coverage_flags_missing_partial_ok():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    # AAA: member all 4 months, priced all 4 -> ok
    # BBB: member all 4 months, priced 2 -> partial
    # CCC: member all 4 months, never priced (delisted, no yfinance data) -> missing
    membership = pd.DataFrame(
        {"date": list(dates) * 3,
         "ticker": ["AAA"] * 4 + ["BBB"] * 4 + ["CCC"] * 4}
    )
    prices = pd.DataFrame(
        {
            "AAA": [10.0, 11, 12, 13],
            "BBB": [5.0, 6, np.nan, np.nan],
            # CCC absent from the price frame entirely
        },
        index=dates,
    )
    cov = compute_coverage(prices, membership).set_index("ticker")
    assert cov.loc["AAA", "status"] == "ok"
    assert cov.loc["AAA", "coverage_ratio"] == 1.0
    assert cov.loc["BBB", "status"] == "partial"
    assert cov.loc["BBB", "priced_months"] == 2
    assert cov.loc["CCC", "status"] == "missing"
    assert cov.loc["CCC", "coverage_ratio"] == 0.0


def test_remove_price_spikes_kills_reverting_tick():
    dates = pd.date_range("2020-01-31", periods=5, freq="ME")
    # A clean series with one corrupt reverting spike at index 2 (0.01 -> 170 -> 0.01).
    prices = pd.DataFrame(
        {"BAD": [50.0, 0.01, 170.0, 0.01, 52.0],
         "OK":  [10.0, 11.0, 12.0, 13.0, 14.0]},
        index=dates,
    )
    cleaned, n = remove_price_spikes(prices, spike_ratio=3.0, hard_return_cap=4.0)
    # The 170 spike AND the surrounding 0.01 dips are nulled; OK untouched.
    assert np.isnan(cleaned.loc[dates[2], "BAD"])
    assert cleaned["OK"].notna().all()
    assert n >= 1


def test_remove_price_spikes_keeps_permanent_move():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    # A genuine permanent doubling (step up that does NOT revert) must survive.
    prices = pd.DataFrame({"X": [10.0, 10.0, 20.0, 20.0]}, index=dates)
    cleaned, n = remove_price_spikes(prices, spike_ratio=3.0, hard_return_cap=4.0)
    assert cleaned["X"].notna().all()
    assert n == 0


def test_coverage_only_counts_membership_months():
    # A ticker priced OUTSIDE its membership window should not get credit.
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    membership = pd.DataFrame({"date": dates[:2], "ticker": ["AAA", "AAA"]})
    prices = pd.DataFrame({"AAA": [1.0, 2, 3, 4]}, index=dates)  # priced all 4
    cov = compute_coverage(prices, membership).set_index("ticker")
    # Member only 2 months, both priced -> 2/2, ok (extra prices ignored).
    assert cov.loc["AAA", "membership_months"] == 2
    assert cov.loc["AAA", "priced_months"] == 2
