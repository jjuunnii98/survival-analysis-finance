"""
Korean corporate financial statements via DART API (전자공시시스템).

Free API key: https://opendart.fss.or.kr/intro/main.do  (즉시 발급)

Setup:
    export DART_API_KEY=your_key_here
    # or pass api_key= argument directly

Requires: pip install opendartreader

Survival setup produced by this module:
  T     = duration_months  (listing → delisting or 2023-12-31)
  event = 1 (상장폐지 / 관리종목 지정), 0 (상장유지, censored)

Covariates (annual, last available year before event):
  debt_ratio        부채비율 (%) = 부채 / 자산 × 100
  roa               총자산이익률 (%) = 당기순이익 / 총자산 × 100
  current_ratio     유동비율 (%) = 유동자산 / 유동부채 × 100
  interest_coverage 이자보상배율 = 영업이익 / 이자비용
  log_total_assets  log(총자산, KRW 백만)
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

# Auto-load .env if present (no dependency on python-dotenv)
_env_file = Path(__file__).parents[2] / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        if "=" in _line and not _line.startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"
OBS_END = pd.Timestamp("2023-12-31")


def _get_dart(api_key: str | None = None):
    import OpenDartReader as _odr
    key = api_key or os.environ.get("DART_API_KEY")
    if not key:
        raise EnvironmentError(
            "DART API key not found.\n"
            "  1. Register at https://opendart.fss.or.kr/intro/main.do (free, instant)\n"
            "  2. Set in .env file: DART_API_KEY=your_key\n"
            "  3. Or pass: api_key='your_key'"
        )
    return _odr(key)


def fetch_company_list(api_key: str | None = None) -> pd.DataFrame:
    """Fetch full KRX company list including delisted status from DART."""
    dart = _get_dart(api_key)
    df = dart.company_all()
    return df


def fetch_financials(corp_code: str, year: int,
                     api_key: str | None = None) -> dict:
    """
    Fetch key financial ratios for a company for a given fiscal year.
    Returns dict with: debt_ratio, roa, current_ratio, interest_coverage, log_total_assets
    """
    dart = _get_dart(api_key)
    try:
        fs = dart.finstate(corp_code, year, reprt_code="11011")  # 사업보고서
        if fs is None or fs.empty:
            return {}

        def get(account: str) -> float | None:
            row = fs[fs["account_nm"].str.contains(account, na=False)]
            if row.empty:
                return None
            val = row.iloc[0]["thstrm_amount"]
            return float(str(val).replace(",", "")) if val else None

        total_assets = get("자산총계")
        total_liab = get("부채총계")
        current_assets = get("유동자산")
        current_liab = get("유동부채")
        net_income = get("당기순이익")
        op_income = get("영업이익")
        interest_exp = get("이자비용")

        result = {}
        if total_assets and total_assets > 0:
            result["log_total_assets"] = np.log(total_assets / 1e6 + 1)
            if total_liab is not None:
                result["debt_ratio"] = total_liab / total_assets * 100
            if net_income is not None:
                result["roa"] = net_income / total_assets * 100
        if current_assets and current_liab and current_liab > 0:
            result["current_ratio"] = current_assets / current_liab * 100
        if op_income and interest_exp and interest_exp > 0:
            result["interest_coverage"] = op_income / interest_exp

        return result
    except Exception as e:
        warnings.warn(f"{corp_code} ({year}): {e}")
        return {}


def build_survival_dataset(api_key: str | None = None,
                            fiscal_year: int = 2022) -> pd.DataFrame:
    """
    Build survival-analysis–ready DataFrame from DART.

    Steps:
      1. Get full company list (listed + delisted)
      2. Fetch last available financial statement before delisting
      3. Compute duration_months and event indicator
    """
    dart = _get_dart(api_key)
    companies = dart.company_all()

    records = []
    from tqdm import tqdm
    for _, row in tqdm(companies.iterrows(), total=len(companies), desc="Fetching financials"):
        corp_code = row.get("corp_code", "")
        listing_date = pd.to_datetime(row.get("est_dt"), errors="coerce")
        if pd.isna(listing_date):
            continue

        # Determine event
        stock_code = row.get("stock_code", "")
        is_listed = bool(stock_code)  # empty stock_code = delisted in DART
        event = 0 if is_listed else 1

        end_date = OBS_END  # censoring point for still-listed
        duration_months = int(
            np.clip(
                round((end_date - listing_date) / np.timedelta64(1, "M")),
                1, 9999,
            )
        )
        if duration_months < 12:
            continue

        fin = fetch_financials(corp_code, fiscal_year, api_key)
        if not fin:
            continue

        records.append({
            "corp_code": corp_code,
            "company_name": row.get("corp_name", ""),
            "market": row.get("corp_cls", ""),   # Y=KOSPI, K=KOSDAQ, N=KONEX
            "duration_months": duration_months,
            "event": event,
            **fin,
        })

    df = pd.DataFrame(records)
    df["market"] = df["market"].map({"Y": "KOSPI", "K": "KOSDAQ", "N": "KONEX"}).fillna("기타")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "krx_survival.parquet"
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} companies → {out}")
    return df


if __name__ == "__main__":
    build_survival_dataset()
