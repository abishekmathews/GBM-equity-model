"""Generate publication-quality figures for the LaTeX report.

Reads the persisted pipeline outputs and writes vector PDFs to reports/figures/.
Run after run.py so all CSVs exist.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import factors as factor_mod
from src.analysis.metrics import ann_return, sharpe
from src.config import load_config
from src.costs.model import apply_costs

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})
NAVY, RUST, GREY = "#1f3a5f", "#b3471f", "#888780"


def _load(cfg):
    proc = Path(cfg["paths"]["processed"])
    return {
        "membership": pd.read_csv(proc / "membership.csv", parse_dates=["date"]),
        "prices": pd.read_csv(proc / "prices_monthly.csv", index_col=0, parse_dates=True),
        "bt": pd.read_csv(proc / "strategy_returns.csv", index_col=0, parse_dates=True),
        "net": pd.read_csv(proc / "net_returns.csv", index_col=0, parse_dates=True),
        "oos": pd.read_csv(proc / "oos_returns.csv", index_col=0, parse_dates=True),
        "ml": pd.read_csv(proc / "ml_returns.csv", index_col=0, parse_dates=True),
    }


def fig_coverage(d, out: Path) -> None:
    m, px = d["membership"], d["prices"]
    priced = px.stack(future_stack=True).dropna().reset_index()
    priced.columns = ["date", "ticker", "p"]
    pset = set(map(tuple, priced[["date", "ticker"]].values))
    m = m.copy()
    m["priced"] = [(dt, tk) in pset for dt, tk in zip(m.date, m.ticker)]
    yr = m.groupby(m.date.dt.year)["priced"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(yr.index, yr.values * 100, color=NAVY, width=0.8)
    ax.axhline(100, color=GREY, lw=0.8, ls="--")
    ax.set_ylabel("% of member-months priced")
    ax.set_xlabel("year")
    ax.set_ylim(0, 105)
    ax.set_title("Price coverage of point-in-time members (survivorship hole)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_demolition(d, out: Path) -> None:
    gross = d["bt"]["gross_return"]
    labels = ["Gross\n(in-sample)", "Walk-forward\nOOS", "Net 10bps\n(OOS)"]
    vals = [sharpe(gross), sharpe(d["oos"]["0bps"]), sharpe(d["oos"]["10bps"])]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(labels, vals, color=[GREY, GREY, RUST], width=0.6)
    ax.axhline(0, color="black", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.012, f"{v:+.2f}",
                ha="center", va="top", fontsize=10)
    ax.set_ylabel("annualised Sharpe ratio")
    ax.set_title("The controlled demolition (naive L/S momentum)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_cumulative(d, out: Path) -> None:
    gross = d["bt"]["gross_return"]
    net = d["net"]["10bps"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    (1 + gross).cumprod().plot(ax=ax, color=NAVY, label="gross (in-sample)")
    (1 + net).cumprod().plot(ax=ax, color=RUST, label="net of costs (10bps)")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("growth of \\$1 (log)")
    ax.set_xlabel("")
    ax.set_title("Naive 12--1 momentum L/S: cumulative growth")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_regimes(d, out: Path) -> None:
    net = d["net"]["10bps"]
    regimes = {
        "2001--07\npre-GFC": ("2001-01-01", "2007-12-31"),
        "2008--09\nGFC": ("2008-01-01", "2009-12-31"),
        "2010--19\nQE bull": ("2010-01-01", "2019-12-31"),
        "2020--26\nCOVID+": ("2020-01-01", "2026-12-31"),
    }
    names, vals = [], []
    for nm, (lo, hi) in regimes.items():
        seg = net[(net.index >= lo) & (net.index <= hi)]
        names.append(nm); vals.append(sharpe(seg))
    colors = [RUST if v < 0 else NAVY for v in vals]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(names, vals, color=colors, width=0.6)
    ax.axhline(0, color="black", lw=0.8)
    for b, v in zip(bars, vals):
        off = -0.05 if v < 0 else 0.05
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}",
                ha="center", va="top" if v < 0 else "bottom", fontsize=10)
    ax.set_ylabel("Sharpe (net 10bps)")
    ax.set_title("Regime robustness")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_factor_loadings(d, cfg, out: Path) -> None:
    net = d["net"]["10bps"]
    factors = factor_mod.fetch_ff_factors(
        net.index.min().strftime("%Y-%m-%d"), net.index.max().strftime("%Y-%m-%d"),
        cfg["factors"]["model"], Path(cfg["paths"]["raw"]))
    cols = ["Mkt-RF", "SMB", "HML", "MOM"]
    reg = factor_mod.factor_regression(net, factors, cols)
    betas = [reg["betas"][c] for c in cols]
    ses = [abs(reg["betas"][c] / reg["beta_tstats"][c]) if reg["beta_tstats"][c] else 0
           for c in cols]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(cols, betas, yerr=ses, color=NAVY, width=0.6,
                  error_kw=dict(ecolor=GREY, capsize=4))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("factor beta (+/- 1 s.e.)")
    ax.set_title(f"Baseline factor loadings (alpha {reg['alpha_annual']:+.1%}/yr, "
                 f"t={reg['alpha_tstat']:+.2f})")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_ml_vs_baseline(d, out: Path) -> None:
    ml_gross = d["ml"]["gross_return"]
    ml_net = apply_costs(ml_gross, d["ml"]["turnover"], 10.0)
    base = d["net"]["10bps"]
    base = base[(base.index >= ml_net.index.min()) & (base.index <= ml_net.index.max())]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    (1 + ml_net).cumprod().plot(ax=ax, color=NAVY, label="ML (GBT), net 10bps")
    (1 + base).cumprod().plot(ax=ax, color=RUST, label="naive momentum, net 10bps")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_ylabel("growth of \\$1")
    ax.set_xlabel("")
    ax.set_title("ML vs. naive momentum (same OOS window)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> None:
    cfg = load_config()
    out = Path("reports/figures"); out.mkdir(parents=True, exist_ok=True)
    d = _load(cfg)
    fig_coverage(d, out / "coverage_by_year.pdf")
    fig_demolition(d, out / "demolition.pdf")
    fig_cumulative(d, out / "cumulative.pdf")
    fig_regimes(d, out / "regimes.pdf")
    fig_factor_loadings(d, cfg, out / "factor_loadings.pdf")
    fig_ml_vs_baseline(d, out / "ml_vs_baseline.pdf")
    print(f"Wrote 6 figures to {out}/")


if __name__ == "__main__":
    main()
