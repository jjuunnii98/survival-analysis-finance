"""
Synthetic Korean listed-company dataset for immediate notebook use.

Mimics the structure of KRX (KOSPI/KOSDAQ) corporate distress data:
  - duration_months : months from listing date to delisting or observation end
  - event           : 1 = delisted (상장폐지), 0 = censored (상장유지)
  - Financial/market covariates matching DART + FinanceDataReader output

Distributions calibrated to 2000-2023 KRX empirical statistics.
"""

import numpy as np
import pandas as pd

SECTORS = [
    "전기·전자", "화학", "금융", "기계·장비", "의약·바이오",
    "건설", "서비스·유통", "운수·창고", "철강·금속", "기타",
]

# Annualized delisting hazard rates (empirically): KOSPI ~1.5%, KOSDAQ ~3.5%
HAZARD_KOSPI = 0.015 / 12   # per month
HAZARD_KOSDAQ = 0.035 / 12


def generate_corporate_data(n: int = 3_000, seed: int = 42,
                            obs_end_months: int = 276) -> pd.DataFrame:
    """
    Args:
        n               : number of companies
        seed            : random seed
        obs_end_months  : observation window (276 ≈ Jan 2000 – Dec 2023)
    """
    rng = np.random.default_rng(seed)

    market = rng.choice(["KOSPI", "KOSDAQ"], size=n, p=[0.33, 0.67])
    sector = rng.choice(SECTORS, size=n,
                        p=[0.20, 0.12, 0.10, 0.10, 0.12, 0.08, 0.10, 0.06, 0.07, 0.05])
    is_kosdaq = (market == "KOSDAQ").astype(float)

    # --- Accounting covariates ---
    # 부채비율: KOSDAQ firms are riskier → higher leverage
    debt_ratio = np.clip(
        rng.lognormal(mean=4.8 + 0.3 * is_kosdaq, sigma=0.6, size=n), 20, 800
    )

    # ROA: healthy firms positive, distressed firms negative
    roa = rng.normal(loc=2.0 - 1.5 * is_kosdaq, scale=5.0, size=n)

    # 유동비율: higher = safer
    current_ratio = np.clip(
        rng.lognormal(mean=4.9 - 0.2 * is_kosdaq, sigma=0.5, size=n), 30, 1000
    )

    # 이자보상배율: <1 means interest not covered → high distress signal
    interest_coverage = np.clip(
        rng.lognormal(mean=1.5 - 0.3 * is_kosdaq, sigma=1.0, size=n), -5, 50
    )

    # --- Market covariates ---
    # log(시가총액) in KRW billion: KOSPI >> KOSDAQ
    log_market_cap = rng.normal(loc=6.5 - 1.5 * is_kosdaq, scale=1.2, size=n)

    # 연환산 주가 변동성: KOSDAQ more volatile
    price_volatility = np.clip(
        rng.lognormal(mean=-1.0 + 0.3 * is_kosdaq, sigma=0.4, size=n), 0.1, 1.5
    )

    # log(총자산) in KRW billion
    log_total_assets = log_market_cap + rng.normal(0.5, 0.4, n)

    # --- Survival time (exponential hazard with covariate adjustment) ---
    base_hazard = np.where(market == "KOSPI", HAZARD_KOSPI, HAZARD_KOSDAQ)
    # Distress multiplier: high debt_ratio, negative ROA, low interest coverage → higher hazard
    distress_score = (
        0.003 * np.clip(debt_ratio - 150, 0, None)
        - 0.05 * roa
        - 0.02 * np.clip(interest_coverage, None, 0)
    )
    hazard = base_hazard * np.exp(np.clip(distress_score, -2, 3))

    # Draw survival time from exponential distribution
    raw_time = rng.exponential(scale=1.0 / hazard)
    duration_months = np.clip(np.round(raw_time), 1, obs_end_months).astype(int)

    # Censoring: firms that survive past obs_end are censored
    event = (duration_months < obs_end_months).astype(int)

    df = pd.DataFrame({
        "market": market,
        "sector": sector,
        "debt_ratio": debt_ratio.round(1),
        "roa": roa.round(2),
        "current_ratio": current_ratio.round(1),
        "interest_coverage": interest_coverage.round(2),
        "log_market_cap": log_market_cap.round(3),
        "price_volatility": price_volatility.round(4),
        "log_total_assets": log_total_assets.round(3),
        "duration_months": duration_months,
        "event": event,
    })
    return df


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).parents[2] / "data" / "sample" / "krx_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_corporate_data(3_000)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows → {out}")
    print(df.head())
    print(f"\nEvent rate : {df['event'].mean():.1%}")
    print(f"Market dist: {df['market'].value_counts().to_dict()}")
