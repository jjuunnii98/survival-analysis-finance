"""One-year-ahead hazard models for the yearly KRX panel (src/data/build_cohort.py).

Every firm-year starts on its landmark date and is followed for at most one year.
Cox models are stratified by landmark year, with standard errors clustered by firm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import rankdata

ACCOUNTING = ["log_total_assets", "debt_ratio", "roa", "current_ratio"]
PRICE = ["price_volatility", "momentum_12m"]
MARKET = ["KOSPI"]
FULL = ACCOUNTING + PRICE + MARKET

# outcome name -> (event column, duration column)
OUTCOMES = {
    "halt": ("event_halt", "halt_duration_months"),
    "long_halt": ("event_long_halt", "long_halt_duration_months"),
    "delisting": ("event_distress", "duration_months"),
    "any_delisting": ("event", "duration_months"),
}


def load(path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    return d.assign(KOSPI=(d["market"] == "KOSPI").astype(int))


def analysis_sample(d: pd.DataFrame) -> pd.DataFrame:
    """Firm-years trading on the landmark date with every covariate observed."""
    return d[d["seasoned"] & d["has_financials"] & (d["halted"] == 0)].dropna(subset=FULL)


def standardize(d: pd.DataFrame, cols: list[str], ref: pd.DataFrame | None = None,
                tails: float = 0.01) -> pd.DataFrame:
    """Winsorize and scale to unit SD using moments of `ref` (default: `d` itself)."""
    ref = d if ref is None else ref
    d = d.copy()
    for c in [c for c in cols if c not in MARKET]:
        lo, hi = ref[c].quantile([tails, 1 - tails])
        r = ref[c].clip(lo, hi)
        d[c] = (d[c].clip(lo, hi) - r.mean()) / r.std()
    return d


def fit(d: pd.DataFrame, cols: list[str] = FULL, outcome: str = "halt",
        tails: float = 0.01) -> CoxPHFitter:
    event, time = OUTCOMES[outcome]
    z = standardize(d, cols, tails=tails)[[*cols, time, event, "landmark", "stock_code"]]
    # Small Newton steps: the default step can diverge when events are rare.
    return CoxPHFitter().fit(z, time, event, strata="landmark", cluster_col="stock_code",
                             fit_options={"step_size": 0.1})


def table(model: CoxPHFitter) -> pd.DataFrame:
    t = model.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    return t.set_axis(["HR", "lower", "upper", "p"], axis=1)


def auc(event, score) -> float:
    event = np.asarray(event)
    n = event.sum()
    if n in (0, len(event)):
        return np.nan
    rank = rankdata(score)[event == 1].sum()
    return (rank - n * (n + 1) / 2) / (n * (len(event) - n))


def out_of_sample(d: pd.DataFrame, cols: list[str], last_train: int = 2019,
                  outcome: str = "halt", draws: int = 500, seed: int = 0) -> dict:
    """Fit on landmarks up to `last_train`, score later ones; firm-clustered bootstrap CI."""
    train, test = d[d["landmark"] <= last_train], d[d["landmark"] > last_train]
    beta = fit(train, cols, outcome).params_
    score = standardize(test, cols, ref=train)[cols].to_numpy() @ beta[cols].to_numpy()
    event = test[OUTCOMES[outcome][0]].to_numpy()
    groups = [np.flatnonzero(g) for g in
              (pd.get_dummies(test["stock_code"]).to_numpy().T)]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        boot.append(auc(event[i], score[i]))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    top = score >= np.quantile(score, 0.9)
    return {"train events": int(train[OUTCOMES[outcome][0]].sum()), "test events": int(event.sum()),
            "test firm-years": len(test), "AUC": auc(event, score), "lower": lo, "upper": hi,
            "top decile events": int(event[top].sum()), "top decile firm-years": int(top.sum())}
