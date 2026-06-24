"""Run the full honest-momentum pipeline end to end.

    python run.py

Each stage reuses cached downloads (data/raw) when present, so a re-run is fast
and deterministic. From a clean checkout the first run fetches Wikipedia
membership, yfinance prices, and Ken French factors.
"""
from __future__ import annotations

import random

import numpy as np

from src.config import load_config
from src.data import prices, universe
from src.signal import momentum
from src.backtest import engine
from src.costs import model as costs
from src.validation import walkforward
from src.report import demolition
from src.ml import features as ml_features
from src.ml import model as ml_model


def main() -> None:
    cfg = load_config()
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[seed={seed}] running full pipeline\n")

    steps = [
        ("universe (point-in-time membership)", universe.build),
        ("prices (ingest + clean)", prices.build),
        ("signal (12-1 momentum + buckets)", momentum.build),
        ("backtest (gross, layer 1)", engine.build),
        ("costs (net, layer 3)", costs.build),
        ("walk-forward (OOS, layer 2)", walkforward.build),
        ("demolition report (layers 4-5 + regimes)", demolition.build),
        ("ml features (panel)", ml_features.build),
        ("ml model (walk-forward GBT + SHAP)", ml_model.build),
    ]
    for name, fn in steps:
        print(f">>> {name}")
        fn()
    print("\nDone. See reports/demolition.md and reports/cumulative_returns.png")


if __name__ == "__main__":
    main()
