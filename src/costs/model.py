"""Transaction-cost model: turn gross returns into net at each cost level.

Cost convention
---------------
``turnover`` here is the one-way turnover reported by the engine
(0.5 * sum |w_t - w_{t-1}|). The total notional transacted at a rebalance
(every buy plus every sell) is therefore ``2 * turnover``. We charge
``bps_per_side`` on each dollar transacted::

    cost_m = (bps_per_side / 1e4) * (2 * turnover_m)
    net_m  = gross_m - cost_m

``bps_per_side`` bundles commission + half-spread + a market-impact allowance
(the project models the round trip via the per-side rate). Costs are reported at
every level in ``config.costs.bps_per_side`` so the demolition shows net
performance as a function of assumed friction, never a single zero-cost number.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config


def apply_costs(
    gross: pd.Series,
    turnover: pd.Series,
    bps_per_side: float,
) -> pd.Series:
    """Net returns after charging ``bps_per_side`` on transacted notional.

    ``turnover`` is one-way; total transacted notional is ``2 * turnover``.
    """
    rate = bps_per_side / 1e4
    cost = rate * 2.0 * turnover.reindex(gross.index).fillna(0.0)
    return (gross - cost).rename(f"net_{int(bps_per_side)}bps")


def net_returns_grid(
    gross: pd.Series,
    turnover: pd.Series,
    bps_levels: list[float],
) -> pd.DataFrame:
    """Net return series for each cost level, as columns."""
    cols = {f"{int(b)}bps": apply_costs(gross, turnover, b) for b in bps_levels}
    return pd.DataFrame(cols)


def build(config_path: str | Path | None = None) -> pd.DataFrame:
    """Apply the configured cost grid to the persisted gross backtest."""
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    bt = pd.read_csv(proc_dir / "strategy_returns.csv", index_col=0, parse_dates=True)

    grid = net_returns_grid(
        bt["gross_return"], bt["turnover"], cfg["costs"]["bps_per_side"]
    )
    grid.to_csv(proc_dir / "net_returns.csv")
    return grid


if __name__ == "__main__":
    from src.analysis.metrics import sharpe, ann_return

    cfg = load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    bt = pd.read_csv(proc_dir / "strategy_returns.csv", index_col=0, parse_dates=True)
    grid = build()
    print("Net of costs (LAYER 3) -- naive L/S, in-sample:")
    print(f"  avg 1-way turnover/month: {bt['turnover'].mean():.1%}")
    print(f"  {'cost':>8} {'ann.return':>12} {'Sharpe':>9}")
    for b in cfg["costs"]["bps_per_side"]:
        col = grid[f"{int(b)}bps"]
        print(f"  {int(b):>5}bps {ann_return(col):>+11.2%} {sharpe(col):>9.2f}")
