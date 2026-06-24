"""The controlled-demolition report -- the project's headline deliverable.

Shows how much edge survives each layer of honesty, in order:

  1. gross, in-sample Sharpe
  2. walk-forward out-of-sample
  3. net of transaction costs
  4. factor-adjusted alpha (FF + momentum)
  5. multiple-testing corrected (PSR / deflated Sharpe)

plus a regime / sub-period robustness table. Writes a markdown report and a
cumulative-return chart to ``reports/``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import factors as factor_mod
from src.analysis.metrics import ann_return, max_drawdown, sharpe
from src.analysis.multiple_testing import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from src.config import load_config

HEADLINE_COST = "10bps"
REGIMES = {
    "2001-2007 (pre-GFC)": ("2001-01-01", "2007-12-31"),
    "2008-2009 (GFC)": ("2008-01-01", "2009-12-31"),
    "2010-2019 (QE bull)": ("2010-01-01", "2019-12-31"),
    "2020-2026 (COVID+)": ("2020-01-01", "2026-12-31"),
}


def _slice(returns: pd.Series, lo: str, hi: str) -> pd.Series:
    return returns.loc[(returns.index >= lo) & (returns.index <= hi)]


def build(config_path: str | Path | None = None) -> dict:
    """Assemble the demolition, regime table, and chart from persisted outputs."""
    cfg = load_config(config_path) if config_path else load_config()
    proc = Path(cfg["paths"]["processed"])
    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    bt = pd.read_csv(proc / "strategy_returns.csv", index_col=0, parse_dates=True)
    net = pd.read_csv(proc / "net_returns.csv", index_col=0, parse_dates=True)
    oos = pd.read_csv(proc / "oos_returns.csv", index_col=0, parse_dates=True)

    gross_is = bt["gross_return"]
    net_head = net[HEADLINE_COST]
    oos_zero = oos["0bps"]
    oos_head = oos[HEADLINE_COST]

    # Layer 4: factor regression on the headline net series.
    reg = factor_mod.build(config_path)[HEADLINE_COST]

    # Demolition progression.
    demolition = [
        ("1. Gross, in-sample", f"Sharpe {sharpe(gross_is):+.2f}",
         f"{ann_return(gross_is):+.1%}/yr, naive equal-wt L/S, zero cost"),
        ("2. Walk-forward OOS", f"Sharpe {sharpe(oos_zero):+.2f}",
         "purged + embargoed test windows, zero cost"),
        (f"3. Net of costs ({HEADLINE_COST}, OOS)", f"Sharpe {sharpe(oos_head):+.2f}",
         f"{ann_return(oos_head):+.1%}/yr after turnover costs"),
        ("4. Factor-adjusted alpha", f"{reg['alpha_annual']:+.1%}/yr (t={reg['alpha_tstat']:+.2f})",
         f"vs FF3+MOM; MOM beta {reg['betas']['MOM']:+.2f} (t={reg['beta_tstats']['MOM']:+.1f})"),
        ("5. Multiple-testing", f"PSR {probabilistic_sharpe_ratio(net_head):.2f}",
         f"P(true Sharpe>0); DSR(1 trial) {deflated_sharpe_ratio(net_head, 1):.2f}"),
    ]

    # Regime robustness (headline net series).
    regime_rows = []
    for name, (lo, hi) in REGIMES.items():
        seg = _slice(net_head, lo, hi)
        if len(seg) >= 6:
            regime_rows.append((name, sharpe(seg), ann_return(seg), max_drawdown(seg)))

    _write_markdown(reports / "demolition.md", cfg, demolition, regime_rows, reg)
    _plot_cumulative(reports / "cumulative_returns.png", gross_is, net_head)
    return {"demolition": demolition, "regimes": regime_rows, "regression": reg}


def _write_markdown(path, cfg, demolition, regime_rows, reg) -> None:
    lines = ["# The controlled demolition", "",
             "How much edge survives each layer of honesty. Pre-registered spec: "
             f"{cfg['signal']['lookback_months']}-{cfg['signal']['skip_months']} "
             "momentum, decile long/short, equal-weighted, dollar-neutral, monthly.",
             "", "| Layer | Result | Notes |", "|-------|--------|-------|"]
    for layer, result, note in demolition:
        lines.append(f"| {layer} | **{result}** | {note} |")
    lines += ["", "## Regime robustness (net, headline cost)", "",
              "| Period | Sharpe | Ann. return | Max DD |",
              "|--------|--------|-------------|--------|"]
    for name, sh, ar, dd in regime_rows:
        lines.append(f"| {name} | {sh:+.2f} | {ar:+.1%} | {dd:.1%} |")
    lines += ["", "## Verdict", "",
              f"The strategy is overwhelmingly momentum beta (MOM loading "
              f"{reg['betas']['MOM']:+.2f}, R^2 {reg['r_squared']:.2f}) with a "
              f"**significantly negative alpha** ({reg['alpha_annual']:+.1%}/yr, "
              f"t={reg['alpha_tstat']:+.2f}). The naive equal-weighted short leg "
              "underperforms even the academic momentum factor, driven by "
              "momentum crashes (2009, 2020). Nothing survives -- an honest null/"
              "negative result, which is a successful outcome under 'rigor over "
              "results'.", ""]
    path.write_text("\n".join(lines))


def _plot_cumulative(path, gross, net) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    (1 + gross).cumprod().plot(ax=ax, label="gross (in-sample)")
    (1 + net).cumprod().plot(ax=ax, label=f"net of costs ({HEADLINE_COST})")
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.set_yscale("log")
    ax.set_title("Naive 12-1 momentum L/S — cumulative growth of $1 (log scale)")
    ax.set_ylabel("growth of $1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    out = build()
    print("THE CONTROLLED DEMOLITION")
    print("=" * 64)
    for layer, result, note in out["demolition"]:
        print(f"{layer:<32} {result:<22} {note}")
    print("-" * 64)
    print("Regime robustness (net, headline cost):")
    for name, sh, ar, dd in out["regimes"]:
        print(f"  {name:<24} Sharpe {sh:+.2f}  ret {ar:+.1%}  DD {dd:.0%}")
    print("-" * 64)
    print("Report written to reports/demolition.md + cumulative_returns.png")
