import pytest
import pandas as pd
from src.data.synthetic import generate_corporate_data

REQUIRED_COLS = {
    "market", "sector", "debt_ratio", "roa", "current_ratio",
    "interest_coverage", "log_market_cap", "price_volatility",
    "log_total_assets", "duration_months", "event",
}


def test_shape():
    df = generate_corporate_data(n=200)
    assert len(df) == 200
    assert REQUIRED_COLS.issubset(df.columns)


def test_event_rate():
    df = generate_corporate_data(n=2000)
    rate = df["event"].mean()
    assert 0.10 < rate < 0.90, f"Unexpected event rate: {rate:.2%}"


def test_duration_positive():
    df = generate_corporate_data(n=500)
    assert (df["duration_months"] >= 1).all()


def test_market_distribution():
    df = generate_corporate_data(n=3000)
    counts = df["market"].value_counts(normalize=True)
    assert counts.get("KOSDAQ", 0) > 0.5, "KOSDAQ should dominate (mirrors KRX reality)"
    assert counts.get("KOSPI", 0) > 0.2


def test_financial_ranges():
    df = generate_corporate_data(n=1000)
    assert (df["debt_ratio"] >= 0).all()
    assert (df["current_ratio"] >= 0).all()
    assert df["price_volatility"].between(0, 2).all()
