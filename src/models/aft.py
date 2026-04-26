"""
Accelerated Failure Time (AFT) models.

Supported distributions: weibull, lognormal, loglogistic
"""

import pandas as pd
from lifelines import WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter

_FITTERS = {
    "weibull": WeibullAFTFitter,
    "lognormal": LogNormalAFTFitter,
    "loglogistic": LogLogisticAFTFitter,
}


def fit_aft(df: pd.DataFrame, distribution: str = "weibull",
            duration_col: str = "duration_months",
            event_col: str = "event",
            covariates: list[str] | None = None,
            penalizer: float = 0.01):
    if distribution not in _FITTERS:
        raise ValueError(f"distribution must be one of {list(_FITTERS)}")

    fitter = _FITTERS[distribution](penalizer=penalizer)
    cols = [duration_col, event_col] + (covariates or [c for c in df.columns
                                                        if c not in (duration_col, event_col)])
    data = df[cols].copy()
    for col in data.columns:
        if data[col].isnull().any():
            data[col] = data[col].fillna(data[col].median())
    fitter.fit(data, duration_col=duration_col, event_col=event_col)
    return fitter


def compare_aft_distributions(df: pd.DataFrame,
                               duration_col: str = "duration_months",
                               event_col: str = "event",
                               covariates: list[str] | None = None) -> pd.DataFrame:
    """Fit all three AFT distributions and compare AIC."""
    records = []
    for name in _FITTERS:
        m = fit_aft(df, name, duration_col, event_col, covariates)
        records.append({"distribution": name, "AIC": m.AIC_, "concordance": m.concordance_index_})
    return pd.DataFrame(records).sort_values("AIC").reset_index(drop=True)
