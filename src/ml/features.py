"""Cross-sectional feature panel for the ML extension.

Every feature is computed at month-end ``t`` from data available at ``t`` only,
masked to point-in-time membership, then cross-sectionally rank-normalised to
[-0.5, 0.5] each month (so the model learns cross-sectional ordering, robust to
regime-level shifts). The label is the cross-sectionally demeaned 1-month
*forward* return.

Lag / no-lookahead convention
-----------------------------
Features use prices at ``t`` and earlier; the label is ``ret_{t+1}`` (a strict
shift(-1)). Training folds use only months before the test block, with the
purged + embargoed splitter removing the last training month whose label
realises inside the test period.

Feature set
-----------
* ``mom_12_1`` 12-1 momentum            * ``vol_12``  trailing 12m volatility (risk)
* ``mom_6_1``  6-1 momentum             * ``ltr``     long-term reversal t-60..t-13 (value proxy)
* ``st_rev``   last-month return (STR)  * ``liq``     log trailing-12m avg dollar volume (liquidity)

Honest data note: free yfinance has no point-in-time fundamentals, so the
"value" feature is the price-based long-term-reversal proxy (long-horizon losers
behave value-like); using current book/market as history would be lookahead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.universe import to_yfinance_symbol

FEATURE_NAMES = ["mom_12_1", "mom_6_1", "st_rev", "vol_12", "ltr", "liq"]


def fetch_monthly_dollar_volume(config_path: str | Path | None = None) -> pd.DataFrame:
    """Monthly average daily dollar volume per ticker (cached), for liquidity."""
    cfg = load_config(config_path) if config_path else load_config()
    raw_dir = Path(cfg["paths"]["raw"])
    proc_dir = Path(cfg["paths"]["processed"])
    cache = raw_dir / "dollar_volume_monthly.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf

    membership = pd.read_csv(proc_dir / "membership.csv", parse_dates=["date"])
    wiki = sorted(membership["ticker"].unique())
    yf_map = {to_yfinance_symbol(t): t for t in wiki}
    yf_tickers = sorted(yf_map)
    start = cfg["universe"]["reliable_start"]
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    frames = []
    for i in range(0, len(yf_tickers), 100):
        batch = yf_tickers[i : i + 100]
        data = yf.download(batch, start=start, end=end, auto_adjust=True,
                           progress=False, threads=True, group_by="column")
        if data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            dv = (data["Close"] * data["Volume"])
        else:
            dv = (data["Close"] * data["Volume"]).to_frame(batch[0])
        frames.append(dv)
    daily_dv = pd.concat(frames, axis=1).reindex(columns=yf_tickers)
    daily_dv.index = pd.to_datetime(daily_dv.index)
    monthly = daily_dv.resample("ME").mean().rename(columns=yf_map)
    monthly.to_csv(cache)
    return monthly


def compute_feature_frames(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Wide (date x ticker) frame per raw feature; all lagged to <= t."""
    ret = prices.pct_change()
    liq_raw = np.log(dollar_volume.where(dollar_volume > 0)).rolling(12).mean()
    return {
        "mom_12_1": prices.shift(1) / prices.shift(13) - 1.0,
        "mom_6_1": prices.shift(1) / prices.shift(7) - 1.0,
        "st_rev": ret,                                   # last-month return at t
        "vol_12": ret.rolling(12).std(),
        "ltr": prices.shift(13) / prices.shift(60) - 1.0,
        "liq": liq_raw.reindex_like(prices),
    }


def forward_label(prices: pd.DataFrame) -> pd.DataFrame:
    """1-month forward return aligned at the formation month (shift(-1))."""
    return prices.pct_change().shift(-1)


def cross_sectional_normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank each row cross-sectionally to [-0.5, 0.5] (NaNs preserved)."""
    return frame.rank(axis=1, pct=True) - 0.5


def _mask(frame: pd.DataFrame, member_mask: pd.DataFrame) -> pd.DataFrame:
    return frame.where(member_mask)


def build_panel(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the long ML panel: [date, ticker, <features...>, fwd_ret].

    Features are masked to membership then cross-sectionally normalised; the
    label is masked and cross-sectionally demeaned. Rows missing any feature or
    the label are dropped.
    """
    member_mask = (
        membership.assign(_in=True)
        .pivot(index="date", columns="ticker", values="_in")
        .reindex(index=prices.index, columns=prices.columns)
        .fillna(False)
    )

    feats = compute_feature_frames(prices, dollar_volume)
    norm = {name: cross_sectional_normalize(_mask(f, member_mask))
            for name, f in feats.items()}

    label = _mask(forward_label(prices), member_mask)
    label = label.sub(label.mean(axis=1), axis=0)  # cross-sectional demean

    parts = [norm[name].stack(future_stack=True).rename(name) for name in FEATURE_NAMES]
    parts.append(label.stack(future_stack=True).rename("fwd_ret"))
    panel = pd.concat(parts, axis=1).dropna().reset_index()
    panel = panel.rename(columns={"level_0": "date", "level_1": "ticker"})
    panel.columns = ["date", "ticker", *FEATURE_NAMES, "fwd_ret"]
    return panel


def build(config_path: str | Path | None = None) -> pd.DataFrame:
    """Load inputs, fetch dollar volume, build and persist the ML panel."""
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    prices = pd.read_csv(proc_dir / "prices_monthly.csv", index_col=0, parse_dates=True)
    membership = pd.read_csv(proc_dir / "membership.csv", parse_dates=["date"])
    dv = fetch_monthly_dollar_volume(config_path)
    dv = dv.reindex(index=prices.index, columns=prices.columns)

    panel = build_panel(prices, dv, membership)
    panel.to_csv(proc_dir / "ml_panel.csv", index=False)
    return panel


if __name__ == "__main__":
    panel = build()
    print(f"ML panel: {len(panel):,} stock-month rows, "
          f"{panel['date'].nunique()} months, {panel['ticker'].nunique()} tickers")
    print(f"  span: {panel['date'].min().date()} -> {panel['date'].max().date()}")
    print(f"  features: {FEATURE_NAMES}")
    print(panel[FEATURE_NAMES + ['fwd_ret']].describe().round(3).to_string())
