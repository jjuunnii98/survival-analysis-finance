"""
Lending Club raw CSV → survival-analysis–ready DataFrame.

Columns produced:
  duration_months : int, months from issue_d to last observed date
  event           : int, 1 = Charged Off / Default, 0 = censored
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = Path(__file__).parents[2] / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
PROCESSED_FILE = Path(__file__).parents[2] / "data" / "processed" / "loans_survival.parquet"

KEEP_COLS = [
    "loan_amnt", "term", "int_rate", "grade", "emp_length",
    "home_ownership", "annual_inc", "purpose", "dti",
    "fico_range_low", "issue_d", "last_pymnt_d", "loan_status",
]

DEFAULT_STATUSES = {"Charged Off", "Default"}
CENSORED_STATUSES = {"Fully Paid", "Current", "In Grace Period",
                     "Late (16-30 days)", "Late (31-120 days)"}


def _parse_term(s: pd.Series) -> pd.Series:
    return s.str.extract(r"(\d+)").astype(float).squeeze()


def _parse_emp_length(s: pd.Series) -> pd.Series:
    s = s.str.extract(r"(\d+)").astype(float).squeeze()
    return s.fillna(0)


def load_raw(path: Path = RAW_FILE, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=KEEP_COLS, nrows=nrows, low_memory=False)


def build_survival_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["loan_status"].isin(DEFAULT_STATUSES | CENSORED_STATUSES)]

    df["event"] = df["loan_status"].isin(DEFAULT_STATUSES).astype(int)
    df["term_months"] = _parse_term(df["term"])
    df["emp_length"] = _parse_emp_length(df["emp_length"])
    df["int_rate"] = df["int_rate"].astype(str).str.replace("%", "").astype(float)

    issue = pd.to_datetime(df["issue_d"], format="%b-%Y")
    last_pmt = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y")

    duration = ((last_pmt - issue) / np.timedelta64(1, "M")).round().astype(float)
    df["duration_months"] = np.where(duration > 0, duration, df["term_months"])
    df["duration_months"] = df["duration_months"].clip(1, df["term_months"]).astype(int)

    drop_cols = ["loan_status", "term", "issue_d", "last_pymnt_d"]
    df = df.drop(columns=drop_cols)
    df = df.dropna(subset=["duration_months", "event", "int_rate", "dti", "annual_inc"])
    return df.reset_index(drop=True)


def run(nrows: int | None = None) -> pd.DataFrame:
    print("Loading raw data …")
    raw = load_raw(nrows=nrows)
    print(f"  {len(raw):,} rows loaded")
    df = build_survival_df(raw)
    print(f"  {len(df):,} rows after cleaning  |  event rate: {df['event'].mean():.1%}")
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_FILE, index=False)
    print(f"Saved → {PROCESSED_FILE}")
    return df


if __name__ == "__main__":
    run()
