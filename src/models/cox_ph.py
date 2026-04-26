"""Cox Proportional Hazards model wrapper."""

import pandas as pd
from lifelines import CoxPHFitter


def fit_cox(df: pd.DataFrame, duration_col: str = "duration_months",
            event_col: str = "event",
            covariates: list[str] | None = None,
            penalizer: float = 0.01) -> CoxPHFitter:
    cph = CoxPHFitter(penalizer=penalizer)
    cols = [duration_col, event_col] + (covariates or [c for c in df.columns
                                                        if c not in (duration_col, event_col)])
    data = df[cols].copy()
    # Impute remaining NaNs with column median so fitter never sees missing values
    for col in data.columns:
        if data[col].isnull().any():
            data[col] = data[col].fillna(data[col].median())
    cph.fit(data, duration_col=duration_col, event_col=event_col)
    return cph


def schoenfeld_test(cph: CoxPHFitter) -> pd.DataFrame:
    """Proportional hazards assumption test via scaled Schoenfeld residuals."""
    return cph.check_assumptions(cph._training_data, show_plots=False, p_value_threshold=0.05,
                                 return_results=True)
