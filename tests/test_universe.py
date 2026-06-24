"""Tests for point-in-time membership reconstruction.

The reconstruction is the survivorship safeguard, so it gets synthetic-data
tests that don't touch the network. The key property: membership_at(d) must
reflect only changes dated on or before d (no lookahead).
"""
from __future__ import annotations

import pandas as pd

from src.data.universe import (
    build_membership_panel,
    membership_at,
    to_yfinance_symbol,
)


def _changes() -> pd.DataFrame:
    # Timeline:
    #   2010-06: AAA added,  ZZZ removed
    #   2015-03: BBB added,  YYY removed
    #   2020-09: AAA removed (a member that later left)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-06-15", "2015-03-10", "2020-09-01"]),
            "added": ["AAA", "BBB", ""],
            "removed": ["ZZZ", "YYY", "AAA"],
        }
    )


# Membership "today" (after all changes): AAA left in 2020, so it's gone;
# BBB present; ZZZ and YYY left long ago; CCC is a never-changing member.
CURRENT = {"BBB", "CCC"}


def test_membership_today_is_current_set():
    after_all = membership_at(pd.Timestamp("2025-01-01"), CURRENT, _changes())
    assert after_all == {"BBB", "CCC"}


def test_undo_single_change():
    # Just before AAA was removed (2020-09), AAA was still a member.
    just_before = membership_at(pd.Timestamp("2020-08-31"), CURRENT, _changes())
    assert just_before == {"AAA", "BBB", "CCC"}


def test_reconstruct_deep_history():
    # Before 2010-06: AAA not yet added, ZZZ still in, BBB not yet added,
    # YYY still in, AAA removal (2020) not yet happened.
    early = membership_at(pd.Timestamp("2010-01-01"), CURRENT, _changes())
    assert early == {"ZZZ", "YYY", "CCC"}


def test_no_lookahead_boundary():
    # On the exact change date, that day's change IS applied (<= date),
    # but a change one day later is NOT.
    on_date = membership_at(pd.Timestamp("2015-03-10"), CURRENT, _changes())
    day_before = membership_at(pd.Timestamp("2015-03-09"), CURRENT, _changes())
    assert "BBB" in on_date          # added on 2015-03-10
    assert "BBB" not in day_before   # not yet, the day before
    assert "YYY" not in on_date      # removed on 2015-03-10
    assert "YYY" in day_before


def test_panel_is_monthly_and_long():
    panel = build_membership_panel(
        CURRENT, _changes(),
        start=pd.Timestamp("2010-01-01"),
        end=pd.Timestamp("2010-12-31"),
    )
    assert list(panel.columns) == ["date", "ticker"]
    assert panel["date"].nunique() == 12  # 12 month-ends in 2010
    # CCC is a permanent member -> present every month.
    assert (panel.groupby("date")["ticker"].apply(lambda s: "CCC" in s.values)).all()


def test_yfinance_symbol_mapping():
    assert to_yfinance_symbol("BRK.B") == "BRK-B"
    assert to_yfinance_symbol("AAPL") == "AAPL"
