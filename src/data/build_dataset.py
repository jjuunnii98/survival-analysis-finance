"""
Build real KRX survival dataset from DART API + FinanceDataReader.

Survival setup:
  Listed   (FDR에 있음)         → event = 0  (상장유지, censored at 2023-12-31)
  Delisted (DART엔 있으나 FDR에 없음) → event = 1  (상장폐지)

Duration:
  - Listed  : est_dt(설립일, listing proxy) → 2023-12-31
  - Delisted: est_dt → last price date from FDR (3-yr window used for stability)

Financial covariates: DART 재무제표 (최근 사업보고서)
Market covariates:    FDR 가격 데이터 (최근 3년, volatility/momentum)

Usage:
    python -m src.data.build_dataset [--sample 200]
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

RAW_DIR  = Path(__file__).parents[2] / "data" / "raw"
PROC_DIR = Path(__file__).parents[2] / "data" / "processed"
OBS_END  = pd.Timestamp("2023-12-31")

# Separate windows for listed vs delisted — avoids FDR Yahoo fallback on long ranges
LISTED_PRICE_START   = "2021-01-01"
LISTED_PRICE_END     = "2023-12-31"
DELISTED_PRICE_START = "2018-01-01"
DELISTED_PRICE_END   = "2022-12-31"


# ── helpers ──────────────────────────────────────────────────────────────────

def _dart_key() -> str:
    env_file = Path(__file__).parents[2] / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("DART_API_KEY="):
                return line.split("=", 1)[1].strip()
    key = os.environ.get("DART_API_KEY", "")
    if not key:
        raise EnvironmentError("DART_API_KEY not set. .env 파일에 추가하거나 export하세요.")
    return key


def _load_dart_corp_list(key: str) -> pd.DataFrame:
    cache = RAW_DIR / "dart_corp_codes.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    r = requests.get(
        f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={key}", timeout=30
    )
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    root = ET.fromstring(z.read(z.namelist()[0]))
    rows = [
        {
            "corp_code":  item.findtext("corp_code"),
            "corp_name":  item.findtext("corp_name"),
            "stock_code": (item.findtext("stock_code") or "").strip(),
        }
        for item in root.findall("list")
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    return df


def _fdr_listed_codes() -> set[str]:
    import FinanceDataReader as fdr
    df = fdr.StockListing("KRX")
    return set(df["Code"].astype(str).str.zfill(6))


def _price_features(symbol: str, is_listed: bool = True) -> dict:
    """
    Market-based risk features.
    Uses shorter 3-year window for listed (avoids Yahoo fallback);
    uses 2018-2022 window for delisted (captures last trading date).
    """
    import FinanceDataReader as fdr
    start = LISTED_PRICE_START if is_listed else DELISTED_PRICE_START
    end   = LISTED_PRICE_END   if is_listed else DELISTED_PRICE_END
    try:
        prices = fdr.DataReader(symbol, start, end)["Close"].dropna()
        if len(prices) < 30:
            return {}
        log_ret = np.log(prices / prices.shift(1)).dropna()
        return {
            "last_price_date":  prices.index[-1],
            "first_price_date": prices.index[0],
            "price_volatility": float(log_ret.std() * np.sqrt(252)),
            "momentum_12m":     float(
                prices.iloc[-1] / prices.iloc[max(-252, -len(prices))] - 1
            ),
        }
    except Exception:
        return {}


def _dart_company_info(corp_code: str, dart) -> dict:
    """Get corp_cls (market type) and est_dt (founding date ≈ listing proxy)."""
    try:
        info = dart.company(corp_code)
        return {
            "corp_cls": info.get("corp_cls", ""),
            "est_dt":   info.get("est_dt", ""),
        }
    except Exception:
        return {}


def _dart_financials(corp_code: str, dart, base_year: int = 2022) -> dict:
    """Financial ratios from DART — tries up to 3 years back."""
    for year in range(base_year, base_year - 4, -1):
        try:
            fs = dart.finstate(corp_code, year)
            if fs is None or fs.empty or len(fs) < 20:
                continue

            def get(kw: str) -> float | None:
                row = fs[fs["account_nm"].str.contains(kw, na=False)]
                if row.empty:
                    return None
                val = str(row.iloc[0]["thstrm_amount"]).replace(",", "").replace(" ", "")
                try:
                    return float(val)
                except ValueError:
                    return None

            total_assets   = get("자산총계")
            total_liab     = get("부채총계")
            current_assets = get("유동자산")
            current_liab   = get("유동부채")
            net_income     = get("당기순이익")
            op_income      = get("영업이익")
            interest_exp   = get("이자비용")

            out: dict = {}
            if total_assets and total_assets > 0:
                out["log_total_assets"] = float(np.log(total_assets / 1e6 + 1))
                if total_liab is not None:
                    out["debt_ratio"] = total_liab / total_assets * 100
                if net_income is not None:
                    out["roa"] = net_income / total_assets * 100
            if current_assets and current_liab and current_liab > 0:
                out["current_ratio"] = current_assets / current_liab * 100
            if op_income is not None and interest_exp and abs(interest_exp) > 1:
                out["interest_coverage"] = op_income / interest_exp

            if len(out) >= 3:
                return out
        except Exception:
            continue
    return {}


# ── main ─────────────────────────────────────────────────────────────────────

def build(sample: int | None = 200, fin_year: int = 2022,
          sleep: float = 0.25) -> pd.DataFrame:
    import OpenDartReader as _odr

    key  = _dart_key()
    dart = _odr(key)

    print("▶ DART 기업 코드 로드 중...")
    corps   = _load_dart_corp_list(key)
    fdr_now = _fdr_listed_codes()

    dart_with_code = corps[corps["stock_code"] != ""].copy()
    dart_codes     = set(dart_with_code["stock_code"])

    # SPAC·펀드 이름 패턴 (재무제표 없음)
    EXCLUDE_KEYWORDS = ("기업인수목적", "투자회사", "선박투자", "부동산투자", "리츠",
                        "인프라", "맹크", "SPC", "SPAC")
    spac_codes = {
        row["stock_code"]
        for _, row in dart_with_code.iterrows()
        if any(kw in str(row["corp_name"]) for kw in EXCLUDE_KEYWORDS)
    }

    # 외국계(9로 시작), SPAC·펀드 제외
    def is_valid(code: str) -> bool:
        return len(code) == 6 and not code.startswith("9") and code not in spac_codes

    listed_codes   = {c for c in (dart_codes & fdr_now)  if is_valid(c)}
    delisted_codes = {c for c in (dart_codes - fdr_now)  if is_valid(c)}
    print(f"   (SPAC/펀드 {len(spac_codes)}개 제외)")

    print(f"   상장유지: {len(listed_codes):,}개 | 상장폐지: {len(delisted_codes):,}개")

    rng = np.random.default_rng(42)
    if sample:
        half = sample // 2
        # 상장폐지 기업은 DART 히트율 ~17% → 목표의 6배 스캔
        sel_listed   = rng.choice(sorted(listed_codes),
                                  min(half, len(listed_codes)), replace=False).tolist()
        delisted_scan = min(half * 6, len(delisted_codes))
        sel_delisted = rng.choice(sorted(delisted_codes),
                                  delisted_scan, replace=False).tolist()
        target = sel_listed + sel_delisted
        print(f"   스캔 목표: 상장유지 {len(sel_listed)}개 + 상장폐지 {len(sel_delisted)}개")
    else:
        target = sorted(listed_codes | delisted_codes)

    code_map = dict(zip(dart_with_code["stock_code"], dart_with_code["corp_code"]))
    name_map = dict(zip(dart_with_code["stock_code"], dart_with_code["corp_name"]))

    records: list[dict] = []
    print(f"▶ {len(target)}개 기업 수집 중...")

    for sc in tqdm(target, desc="Collecting"):
        corp_code = code_map.get(sc)
        if not corp_code:
            continue

        # --- 재무제표 ---
        fin = _dart_financials(corp_code, dart, fin_year)
        if not fin:
            time.sleep(sleep)
            continue

        # --- Survival 이벤트 (시장 분기 전에 먼저 계산) ---
        event = 0 if sc in fdr_now else 1

        # --- DART 회사 기본정보 ---
        info     = _dart_company_info(corp_code, dart)
        corp_cls = info.get("corp_cls", "")
        # 상장폐지 기업은 corp_cls='E'로 변경됨 → 가격 데이터 기간으로 시장 추정
        if corp_cls in ("Y",):
            market = "KOSPI"
        elif corp_cls in ("K",):
            market = "KOSDAQ"
        elif corp_cls == "E" and event == 1:
            # 상장폐지 기업: 종목코드 범위로 KOSPI/KOSDAQ 구분 (근사값)
            # KOSPI 주요 코드대: 000001~009999, 010000~089999 일부
            sc_int = int(sc)
            market = "KOSPI" if sc_int < 50000 else "KOSDAQ"
        else:
            time.sleep(sleep)
            continue

        # --- 가격 특징 (window differs by event status) ---
        is_listed_company = sc in fdr_now
        pf = _price_features(sc, is_listed=is_listed_company)

        # est_dt 파싱 (설립일 → listing date proxy)
        est_raw = info.get("est_dt", "")
        try:
            listing_date = pd.Timestamp(est_raw) if len(est_raw) == 8 else None
        except Exception:
            listing_date = None

        if event == 1 and pf:
            # 상장폐지: last price date를 상장폐지 시점으로 사용
            end_date = pf["last_price_date"]
        else:
            end_date = OBS_END

        if listing_date is None or end_date <= listing_date:
            time.sleep(sleep)
            continue

        duration = round((end_date - listing_date).days / 30.44)
        if duration < 12:
            time.sleep(sleep)
            continue

        rec: dict = {
            "stock_code":      sc,
            "corp_name":       name_map.get(sc, ""),
            "market":          market,
            "duration_months": int(np.clip(duration, 1, 276)),
            "event":           event,
            **fin,
        }
        if pf:
            rec["price_volatility"] = pf["price_volatility"]
            rec["momentum_12m"]     = pf["momentum_12m"]

        records.append(rec)
        time.sleep(sleep)

    if not records:
        raise RuntimeError("수집된 레코드 없음. 네트워크 또는 API 키 확인 필요.")

    df = pd.DataFrame(records)
    print(f"  원본 수집: {len(df)}개 | 이벤트율: {df['event'].mean():.1%}")

    # 재무 결측치 → 시장구분별 중앙값 대체
    num_cols = ["debt_ratio", "roa", "current_ratio", "interest_coverage",
                "log_total_assets", "price_volatility"]
    for col in num_cols:
        if col in df.columns:
            df[col] = df.groupby("market")[col].transform(
                lambda x: x.fillna(x.median())
            )

    df = df.dropna(subset=["duration_months", "event", "debt_ratio"])

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out = PROC_DIR / "krx_survival.parquet"
    df.to_parquet(out, index=False)

    print(f"\n✓ 저장 완료 → {out}")
    print(f"  최종 {len(df):,}개 | 이벤트율: {df['event'].mean():.1%}")
    print(df[["corp_name", "market", "duration_months", "event",
              "debt_ratio", "roa"]].head(10).to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--year",   type=int, default=2022)
    args = parser.parse_args()
    build(sample=args.sample, fin_year=args.year)
