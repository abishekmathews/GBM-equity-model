"""Fama-French (+ momentum) factor regression -- demolition layer 4.

The real question is not "is the Sharpe positive" but "is there alpha left after
controlling for known factor exposure, especially momentum itself". A
dollar-neutral long-short book is self-financing, so we regress its raw returns
(no risk-free subtraction) on the factor returns::

    r_strat_t = alpha + b_mkt*MktRF_t + b_smb*SMB_t + b_hml*HML_t + b_mom*MOM_t + e_t

Standard errors are Newey-West (HAC) to be robust to autocorrelation /
heteroskedasticity in monthly returns. We report alpha (monthly and annualised)
with its t-stat -- a large momentum beta with no alpha means "this is just
cheap momentum", which is the honest verdict to surface.

Factors come from the Ken French Data Library via pandas-datareader, cached to
data/raw for reproducibility.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

from src.config import load_config


def fetch_ff_factors(
    start: str,
    end: str,
    model: str = "ff3",
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Monthly FF factors + momentum, in decimal returns, indexed by month-end.

    Columns: Mkt-RF, SMB, HML, RF, MOM (+ RMW, CMA if model == 'ff5').
    """
    cache = (cache_dir / f"ff_factors_{model}.csv") if cache_dir else None
    if cache is not None and cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    from pandas_datareader import data as pdr

    base = "F-F_Research_Data_5_Factors_2x3" if model == "ff5" else "F-F_Research_Data_Factors"
    ff = pdr.DataReader(base, "famafrench", start, end)[0] / 100.0
    mom = pdr.DataReader("F-F_Momentum_Factor", "famafrench", start, end)[0] / 100.0
    mom.columns = ["MOM"]

    out = ff.join(mom)
    # PeriodIndex (monthly) -> month-end timestamps to match strategy returns.
    out.index = out.index.to_timestamp("M") + pd.offsets.MonthEnd(0)
    out = out.dropna()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache)
    return out


def factor_regression(
    strat: pd.Series,
    factors: pd.DataFrame,
    factor_cols: list[str],
    hac_lags: int = 6,
) -> dict:
    """Regress strategy returns on factors with Newey-West (HAC) errors.

    Returns a dict with alpha (monthly + annualised), its t-stat and p-value,
    per-factor betas with t-stats, R^2 and n.
    """
    df = pd.concat([strat.rename("y"), factors[factor_cols]], axis=1).dropna()
    y = df["y"]
    X = sm.add_constant(df[factor_cols])
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    alpha_m = float(fit.params["const"])
    return {
        "alpha_monthly": alpha_m,
        "alpha_annual": (1.0 + alpha_m) ** 12 - 1.0,
        "alpha_tstat": float(fit.tvalues["const"]),
        "alpha_pvalue": float(fit.pvalues["const"]),
        "betas": {c: float(fit.params[c]) for c in factor_cols},
        "beta_tstats": {c: float(fit.tvalues[c]) for c in factor_cols},
        "r_squared": float(fit.rsquared),
        "n": int(fit.nobs),
    }


def build(config_path: str | Path | None = None) -> dict:
    """Run the factor regression on the headline (10bps) net return series."""
    cfg = load_config(config_path) if config_path else load_config()
    proc_dir = Path(cfg["paths"]["processed"])
    raw_dir = Path(cfg["paths"]["raw"])
    net = pd.read_csv(proc_dir / "net_returns.csv", index_col=0, parse_dates=True)

    model = cfg["factors"]["model"]
    factors = fetch_ff_factors(
        start=net.index.min().strftime("%Y-%m-%d"),
        end=net.index.max().strftime("%Y-%m-%d"),
        model=model,
        cache_dir=raw_dir,
    )
    base_cols = ["Mkt-RF", "SMB", "HML"] + (["RMW", "CMA"] if model == "ff5" else [])
    factor_cols = base_cols + ["MOM"]

    results = {col: factor_regression(net[col], factors, factor_cols)
               for col in net.columns}
    return results


if __name__ == "__main__":
    cfg = load_config()
    results = build()
    headline = "10bps" if "10bps" in results else list(results)[0]
    r = results[headline]
    print(f"Factor regression (LAYER 4) -- {cfg['factors']['model'].upper()} + MOM, "
          f"net {headline}, HAC errors:")
    print(f"  n={r['n']} months, R^2={r['r_squared']:.2f}")
    print(f"  alpha: {r['alpha_monthly']:+.4%}/mo  ({r['alpha_annual']:+.2%}/yr)  "
          f"t={r['alpha_tstat']:+.2f}  p={r['alpha_pvalue']:.3f}")
    print("  factor loadings (beta, t):")
    for c in r["betas"]:
        print(f"    {c:<7} {r['betas'][c]:+.3f}  (t={r['beta_tstats'][c]:+.2f})")
    print("  Interpretation: large +MOM beta with ~0 (or negative) alpha => "
          "just momentum, no edge.")
