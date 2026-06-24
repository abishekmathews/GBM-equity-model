"""Apply the walk-forward splitter to the strategy returns (demolition layer 2).

Produces the out-of-sample return series (the strategy evaluated only over the
test windows) at each cost level, and reports its Sharpe next to in-sample.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.validation.splitter import (
    embargo_months_from_days,
    oos_positions,
    walk_forward_splits,
)


def make_splits(n: int, cfg: dict) -> list:
    """Build folds from config for ``n`` monthly observations."""
    v = cfg["validation"]
    return walk_forward_splits(
        n=n,
        initial_train=v["initial_train_months"],
        test_size=v["test_size_months"],
        embargo=embargo_months_from_days(v["embargo_days"]),
        label_span=v["label_span_months"],
        expanding=(v["window"] == "expanding"),
    )


def build(config_path: str | Path | None = None) -> pd.DataFrame:
    """Restrict each cost level's return series to the OOS test windows."""
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    net = pd.read_csv(proc_dir / "net_returns.csv", index_col=0, parse_dates=True)

    splits = make_splits(len(net), cfg)
    oos_idx = net.index[oos_positions(splits)]
    oos = net.loc[oos_idx]
    oos.to_csv(proc_dir / "oos_returns.csv")
    return oos


if __name__ == "__main__":
    from src.analysis.metrics import ann_return, sharpe

    cfg = load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    net = pd.read_csv(proc_dir / "net_returns.csv", index_col=0, parse_dates=True)
    splits = make_splits(len(net), cfg)
    oos = build()

    print("Walk-forward OOS (LAYER 2) -- purged + embargoed, naive L/S:")
    print(f"  {len(splits)} folds | in-sample {len(net)} mo "
          f"-> OOS {len(oos)} mo ({oos.index.min().date()} -> {oos.index.max().date()})")
    print(f"  {'cost':>7} {'IS Sharpe':>10} {'OOS Sharpe':>11}")
    for col in net.columns:
        print(f"  {col:>7} {sharpe(net[col]):>10.2f} {sharpe(oos[col]):>11.2f}")
    print("  (OOS ~ IS is expected: the signal is fixed, nothing is fitted on train.)")
