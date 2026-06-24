"""ML extension: walk-forward gradient-boosted cross-sectional return model.

A HistGradientBoostingRegressor (same gradient-boosted-trees family as XGBoost,
swapped only because this environment lacks the OpenMP runtime XGBoost needs)
predicts next-month cross-sectional returns from the feature panel. Predictions
are generated strictly out-of-sample via the purged + embargoed walk-forward
splitter, ranked into deciles, and fed through the SAME backtest engine and cost
model as the baseline -- so the comparison is apples-to-apples.

Honesty notes
-------------
* Hyperparameters are fixed a priori (no grid search), so there is no hidden
  in-sample optimisation to deflate. This is logged as a *second* pre-registered
  specification; if it shines, the multiple-testing layer applies.
* Predictions exist only on test months, so the resulting return series is
  inherently out-of-sample.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.analysis import factors as factor_mod
from src.analysis.metrics import ann_return, sharpe
from src.analysis.multiple_testing import probabilistic_sharpe_ratio
from src.backtest import engine
from src.config import load_config
from src.costs.model import apply_costs
from src.ml.features import FEATURE_NAMES
from src.signal.momentum import assign_buckets
from src.validation.splitter import embargo_months_from_days, walk_forward_splits


def model_params(seed: int) -> dict:
    """Fixed, pre-registered hyperparameters (no tuning on the data)."""
    return dict(
        learning_rate=0.05,
        max_iter=300,
        max_depth=3,
        l2_regularization=1.0,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=seed,
    )


def walk_forward_predict(
    panel: pd.DataFrame,
    dates: pd.DatetimeIndex,
    splits: list,
    params: dict,
    feature_names: list[str] = FEATURE_NAMES,
) -> pd.DataFrame:
    """Out-of-sample predictions over all test folds: [date, ticker, pred]."""
    preds = []
    for train_pos, test_pos in splits:
        train_dates = set(dates[train_pos])
        test_dates = set(dates[test_pos])
        tr = panel[panel["date"].isin(train_dates)]
        te = panel[panel["date"].isin(test_dates)]
        if tr.empty or te.empty:
            continue
        m = HistGradientBoostingRegressor(**params)
        m.fit(tr[feature_names].to_numpy(), tr["fwd_ret"].to_numpy())
        p = m.predict(te[feature_names].to_numpy())
        preds.append(te[["date", "ticker"]].assign(pred=p))
    return pd.concat(preds, ignore_index=True)


def predictions_to_returns(
    preds: pd.DataFrame,
    prices: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """Rank OOS predictions into deciles and run them through the engine."""
    pred_wide = preds.pivot(index="date", columns="ticker", values="pred")
    pred_wide = pred_wide.reindex(index=prices.index).sort_index()
    buckets = assign_buckets(pred_wide, cfg["signal"]["n_buckets"])
    return engine.run_backtest(
        buckets, prices, cfg["backtest"]["long_bucket"], cfg["backtest"]["short_bucket"]
    )


def _shap_summary(panel: pd.DataFrame, params: dict, out_png: Path) -> dict:
    """Fit on the full panel and save a SHAP summary; return mean |SHAP| per feature."""
    import shap

    X = panel[FEATURE_NAMES].to_numpy()
    m = HistGradientBoostingRegressor(**params).fit(X, panel["fwd_ret"].to_numpy())
    sample = panel[FEATURE_NAMES].sample(min(3000, len(panel)), random_state=params["random_state"])
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(sample.to_numpy())

    plt.figure()
    shap.summary_plot(sv, sample, feature_names=FEATURE_NAMES, show=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close()
    importance = dict(zip(FEATURE_NAMES, np.abs(sv).mean(axis=0)))
    return dict(sorted(importance.items(), key=lambda kv: -kv[1]))


def build(config_path: str | Path | None = None) -> dict:
    """Full ML walk-forward backtest + SHAP; persists returns and report."""
    cfg = load_config(config_path) if config_path else load_config()
    proc = Path(cfg["paths"]["processed"])
    raw = Path(cfg["paths"]["raw"])
    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    panel = pd.read_csv(proc / "ml_panel.csv", parse_dates=["date"])
    prices = pd.read_csv(proc / "prices_monthly.csv", index_col=0, parse_dates=True)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))

    v = cfg["validation"]
    splits = walk_forward_splits(
        n=len(dates),
        initial_train=v["initial_train_months"],
        test_size=v["test_size_months"],
        embargo=embargo_months_from_days(v["embargo_days"]),
        label_span=v["label_span_months"],
        expanding=(v["window"] == "expanding"),
    )
    preds = walk_forward_predict(panel, dates, splits, model_params(cfg.get("seed", 42)))
    result = predictions_to_returns(preds, prices, cfg)
    result.to_csv(proc / "ml_returns.csv")

    importance = _shap_summary(panel, model_params(cfg.get("seed", 42)),
                               reports / "shap_summary.png")
    return {"returns": result, "splits": splits, "importance": importance}


if __name__ == "__main__":
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    out = build()
    ml = out["returns"]
    gross = ml["gross_return"]
    net = apply_costs(gross, ml["turnover"], 10.0)

    # Apples-to-apples: baseline net 10bps over the SAME OOS window.
    base_net = pd.read_csv(proc / "net_returns.csv", index_col=0, parse_dates=True)["10bps"]
    win = (base_net.index >= gross.index.min()) & (base_net.index <= gross.index.max())
    base_win = base_net[win]

    factors = factor_mod.fetch_ff_factors(
        gross.index.min().strftime("%Y-%m-%d"), gross.index.max().strftime("%Y-%m-%d"),
        cfg["factors"]["model"], Path(cfg["paths"]["raw"]))
    fcols = ["Mkt-RF", "SMB", "HML", "MOM"]
    reg = factor_mod.factor_regression(net, factors, fcols)

    print("ML EXTENSION -- HistGradientBoosting, walk-forward OOS")
    print("=" * 64)
    print(f"OOS span: {gross.index.min().date()} -> {gross.index.max().date()} "
          f"({len(gross)} months, {len(out['splits'])} folds)")
    print(f"{'':<26}{'ML':>12}{'baseline':>12}")
    print(f"{'gross Sharpe (OOS)':<26}{sharpe(gross):>12.2f}{sharpe(base_win):>12.2f}")
    print(f"{'net 10bps Sharpe':<26}{sharpe(net):>12.2f}{sharpe(base_win):>12.2f}")
    print(f"{'net 10bps ann.return':<26}{ann_return(net):>+12.1%}{ann_return(base_win):>+12.1%}")
    print(f"{'PSR (net 10bps)':<26}{probabilistic_sharpe_ratio(net):>12.2f}"
          f"{probabilistic_sharpe_ratio(base_win):>12.2f}")
    print("-" * 64)
    print(f"Factor-adjusted alpha (ML, net 10bps, vs FF3+MOM, HAC):")
    print(f"  alpha {reg['alpha_annual']:+.1%}/yr  t={reg['alpha_tstat']:+.2f}  "
          f"MOM beta {reg['betas']['MOM']:+.2f} (t={reg['beta_tstats']['MOM']:+.1f})  "
          f"R^2={reg['r_squared']:.2f}")
    print("-" * 64)
    print("SHAP mean |impact| (feature importance):")
    for f, imp in out["importance"].items():
        print(f"  {f:<10} {imp:.5f}")
    print("Saved reports/shap_summary.png")
