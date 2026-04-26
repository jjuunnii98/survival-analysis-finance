"""
KRX market data collection via FinanceDataReader.

Fetches currently listed companies with market-based covariates.
No API key required.

Usage:
    from src.data.krx import fetch_listed_universe
    df = fetch_listed_universe()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).parents[2] / "data" / "raw"


def fetch_listed_universe(market: str = "KRX") -> pd.DataFrame:
    """
    Fetch current KRX listed companies with market cap and sector.

    Returns columns: Code, Name, Market, Marcap, Stocks
    """
    import FinanceDataReader as fdr

    df = fdr.StockListing(market)
    df = df.rename(columns={"Code": "symbol", "Name": "company_name",
                             "Market": "market", "Marcap": "market_cap",
                             "Stocks": "shares"})
    df = df[["symbol", "company_name", "market", "market_cap", "shares"]].copy()
    df = df.dropna(subset=["market_cap"])
    df["log_market_cap"] = np.log(df["market_cap"].clip(lower=1e6))
    return df.reset_index(drop=True)


def fetch_price_features(symbol: str, start: str = "2018-01-01",
                         end: str = "2023-12-31") -> dict:
    """
    Compute market-based risk features for a single stock.

    Returns: price_volatility (annualized), momentum_12m
    """
    import FinanceDataReader as fdr

    try:
        prices = fdr.DataReader(symbol, start, end)["Close"].dropna()
        if len(prices) < 120:
            return {}
        log_ret = np.log(prices / prices.shift(1)).dropna()
        return {
            "price_volatility": float(log_ret.std() * np.sqrt(252)),
            "momentum_12m": float(prices.iloc[-1] / prices.iloc[-252] - 1)
            if len(prices) >= 252 else float(prices.iloc[-1] / prices.iloc[0] - 1),
        }
    except Exception:
        return {}


def build_market_features(symbols: list[str], start: str = "2018-01-01",
                           end: str = "2023-12-31",
                           verbose: bool = True) -> pd.DataFrame:
    """Batch-fetch price features for a list of symbols."""
    from tqdm import tqdm

    records = []
    for sym in tqdm(symbols, disable=not verbose, desc="Fetching price data"):
        feat = fetch_price_features(sym, start, end)
        if feat:
            feat["symbol"] = sym
            records.append(feat)
    return pd.DataFrame(records)
