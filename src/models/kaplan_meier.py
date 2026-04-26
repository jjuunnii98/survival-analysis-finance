"""Kaplan-Meier survival curve estimation and log-rank tests."""

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
import pandas as pd


def fit_km(df: pd.DataFrame, duration_col: str = "duration_months",
           event_col: str = "event") -> KaplanMeierFitter:
    kmf = KaplanMeierFitter()
    kmf.fit(df[duration_col], df[event_col])
    return kmf


def fit_km_by_group(df: pd.DataFrame, group_col: str,
                    duration_col: str = "duration_months",
                    event_col: str = "event") -> dict[str, KaplanMeierFitter]:
    fitters = {}
    for label, grp in df.groupby(group_col):
        kmf = KaplanMeierFitter(label=str(label))
        kmf.fit(grp[duration_col], grp[event_col])
        fitters[label] = kmf
    return fitters


def logrank(df: pd.DataFrame, group_col: str,
            duration_col: str = "duration_months",
            event_col: str = "event") -> dict:
    groups = df[group_col].unique()
    if len(groups) == 2:
        g1, g2 = groups
        mask1, mask2 = df[group_col] == g1, df[group_col] == g2
        result = logrank_test(
            df.loc[mask1, duration_col], df.loc[mask2, duration_col],
            df.loc[mask1, event_col],   df.loc[mask2, event_col],
        )
        return {"test": "logrank", "p_value": result.p_value, "test_statistic": result.test_statistic}
    else:
        result = multivariate_logrank_test(df[duration_col], df[group_col], df[event_col])
        return {"test": "multivariate_logrank", "p_value": result.p_value,
                "test_statistic": result.test_statistic}
