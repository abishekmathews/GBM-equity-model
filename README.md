# Honest momentum backtest

A systematic cross-sectional equity momentum strategy with a deliberately
*honest* backtest. The value of this project is methodological rigor, not the
size of any performance number. The headline deliverable is a "controlled
demolition": one Sharpe ratio shown shrinking as each layer of honesty is
applied — gross in-sample → walk-forward out-of-sample → net of costs →
factor-adjusted alpha → multiple-testing corrected.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Pipeline status

| Stage | Module | Status |
|-------|--------|--------|
| 0 Scaffold / config | `config.yaml`, `src/config.py` | done |
| 1 Point-in-time universe | `src/data/universe.py` | done |
| 1b Price ingestion + coverage | `src/data/prices.py` | done |
| 2 Signal (12-1 momentum) | `src/signal/momentum.py` | done |
| 2b Price cleaning (bad ticks) | `src/data/prices.py` | done |
| 3 Backtest engine (gross, layer 1) | `src/backtest/engine.py` | done |
| 4 Cost model (layer 3) | `src/costs/model.py` | done |
| 5 Walk-forward validation (layer 2) | `src/validation/` | done |
| 6 Factor regression (l.4) + MT correction (l.5) | `src/analysis/` | done |
| 7 Report ("demolition" table) | `src/report/demolition.py` | done |
| 8 ML extension (GBT + SHAP) | `src/ml/` | done |

Run the whole pipeline (reuses cached downloads):

```bash
.venv/bin/python run.py   # -> reports/demolition.md + cumulative_returns.png
```

Build the universe:

```bash
.venv/bin/python -m src.data.universe   # writes data/processed/membership.csv
```

## Survivorship bias — what we do and its limits

Survivorship bias is the first trap. `yfinance` only serves tickers that still
trade today; building the universe from *current* index membership would
silently delete every delisted, bankrupt, or acquired firm and flatter returns.

**What we do (option a — point-in-time reconstruction).** We reconstruct
historical S&P 500 membership from Wikipedia's current-constituents table plus
its dated "Selected changes" log, walking the change-log backwards from today.
`membership_at(d)` uses only changes dated on or before `d` (no lookahead). This
recovers ~340 names that have left the index since 2000 (e.g. Lehman Brothers
exits 2008-08, Monsanto 2018, Yahoo 2017, Kodak 2010) — names a naive universe
would erase.

**Residual bias and direction.** Two limitations remain, both documented rather
than hidden:

1. **The changes log is incomplete**, especially for older events — e.g. Bear
   Stearns' 2008 removal is not recorded, and old-GM's pre-2009 membership is
   missing. Membership is therefore treated as reliable only from
   `universe.reliable_start` (2000-01) and is still imperfect within that span.
2. **The binding constraint is prices, not membership** — and we measured it.
   Of 843 ever-members, yfinance prices 581 well (>=99% of their membership
   months), 55 partially, and **207 not at all**. At the panel level, **78.2%
   of the 161,437 (month, member) observations are priced; 21.8% are an
   unpriceable hole** (`data/processed/price_coverage.csv`).

**The hole has the exact signature of survivorship bias:**

* **All 207 fully-missing tickers are departed members** (0 are current) —
  i.e. precisely the delisted / acquired / bankrupt firms whose omission
  flatters returns (YHOO, XLNX, TIF, WBA, JDSU, CEPH, …).
* **It is worst in early history**: priced fraction of member-months rises from
  **61% (2000) → 69% (2008) → 84% (2016) → 98% (2024)**. The recent decade is
  nearly clean; the early-2000s are badly holed.

**Direction: still flatters returns**, concentrated in departed names and early
years — but materially less than naive current-membership (which would price
0% of departed firms). Mitigation options under consideration: start the
backtest later (e.g. >=2010, where coverage exceeds ~80%), and/or remap some of
the 207 missing tickers to their post-event symbols. A fully clean fix would
require a paid point-in-time database (e.g. CRSP).

## Preliminary finding (layer 1: gross, in-sample)

The pre-registered strategy (long top decile, short bottom decile,
equal-weighted, dollar-neutral, 2001-03 → 2026-06):

| Leg | Ann. return | Ann. vol | Sharpe |
|-----|------------|----------|--------|
| Long (top-decile winners) | +11.7% | 18.6% | **0.69** |
| Bottom decile (held long)  | +11.9% | 30.0% | 0.52 |
| **L/S (long top, short bottom)** | **−6.2%** | 25.2% | **−0.11** |

Momentum works on the **long side** (Sharpe 0.69 gross), but the naive
equal-weighted **short leg destroys it**: the worst months are 2009-03/04/05,
2002-11 and 2020-11 — the classic *momentum crashes* (Daniel & Moskowitz),
where beaten-down losers rebound violently after a market bottom (2009 alone:
−74.5%). This is a real, documented phenomenon, not a data artefact (prices are
cleaned of corrupt ticks first). One-way turnover is ~54%/month, so costs will
only push the L/S further negative.

So even **before** the honest layers (walk-forward, costs, factor adjustment),
the naive L/S is already a near-null/negative result — itself a legitimate
outcome under "rigor over results". The open question is whether anything (e.g.
the long leg, or a crash-managed variant) survives; the strategy spec stays
pre-registered and untouched unless deliberately changed.

## The controlled demolition (full result)

| Layer | Result | Notes |
|-------|--------|-------|
| 1. Gross, in-sample | Sharpe **−0.11** | −6.2%/yr, naive equal-wt L/S, zero cost |
| 2. Walk-forward OOS | Sharpe **−0.14** | purged + embargoed test windows |
| 3. Net of costs (10bps) | Sharpe **−0.19** | −7.8%/yr after turnover |
| 4. Factor-adjusted alpha | **−7.9%/yr (t=−3.24)** | vs FF3+MOM; MOM beta +1.41 (t=29.6), R²=0.81 |
| 5. Multiple-testing | PSR **0.20** | P(true Sharpe>0); DSR(1 trial) 0.20 |

**Verdict:** the strategy is overwhelmingly momentum beta with a *significantly
negative* alpha — the naive equal-weighted short leg underperforms even the
academic momentum factor, wrecked by momentum crashes (GFC sub-period Sharpe
−1.24). Nothing survives. An honest null/negative result, which under "rigor
over results" is a success, not a failure. Full table + regimes:
`reports/demolition.md`.

## ML extension (phase two)

A gradient-boosted-trees model predicts next-month cross-sectional returns from
six lagged features — `mom_12_1`, `mom_6_1`, `st_rev`, `vol_12`, `ltr`
(long-term-reversal value proxy), `liq` (log dollar volume) — generated strictly
out-of-sample via the purged + embargoed walk-forward splitter, ranked into
deciles, and run through the *same* engine and cost model. Hyperparameters are
fixed a priori (no tuning), and it is logged as a second pre-registered spec.

> **Implementation note:** the spec names XGBoost; this environment lacks the
> OpenMP runtime XGBoost's macOS build needs (no Homebrew), so we use
> scikit-learn's `HistGradientBoostingRegressor` — the same gradient-boosted-trees
> algorithm. Methodology is identical.

Apples-to-apples vs. the naive baseline over the same 2010-2026 OOS window:

| Metric | ML | Baseline |
|--------|----|----------|
| Gross Sharpe (OOS) | **0.35** | 0.05 |
| Net 10bps Sharpe | **0.16** | 0.05 |
| Net 10bps ann. return | +1.2% | −0.9% |
| Factor-adjusted alpha | **+0.6%/yr (t=0.27)** | — |
| PSR (net 10bps) | 0.75 | 0.58 |

**SHAP** ranks `vol_12` (low-volatility), `ltr` and `st_rev` (reversal) above the
momentum features, and the model carries a *negative* MOM beta (−0.47, t=−5.2) —
i.e. it learned to tilt **away** from naive momentum and toward low-vol/reversal,
sidestepping the momentum crashes that sank the baseline.

**Verdict:** the ML model is a real improvement on raw/net Sharpe, but its
**factor-adjusted alpha is statistically indistinguishable from zero**
(t=0.27). The gains are explained by factor exposures (low-vol / reversal /
anti-momentum), not genuine alpha. An honest "better, but no proven edge" — the
demolition stands. See `reports/shap_summary.png`.

## Rigor rules

See `CLAUDE.md` for the full specification. The non-negotiables: no lookahead,
realistic transaction costs, walk-forward (never k-fold) validation with purge +
embargo, factor-adjusted alpha with t-stats, multiple-testing correction, and
regime/sub-period robustness. Tests must pass before any result is reported.

## Tests

```bash
.venv/bin/python -m pytest -q
```
