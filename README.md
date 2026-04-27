# Survival Analysis of Corporate Delisting Risk in the Korean Stock Market

**Cox Proportional Hazards and Accelerated Failure Time Models with KOSPI/KOSDAQ Panel Data (2000–2023)**

**Author**: 송준영 (Junyeong Song), Yonsei University  
**Working Paper** — April 2026

[![SSRN](https://img.shields.io/badge/SSRN-Working%20Paper-blue)](https://papers.ssrn.com/abstract=6656258)  
**Paper**: https://papers.ssrn.com/abstract=6656258

---

## Overview

This project applies event-history (survival) analysis to predict **corporate delisting risk** among Korean Exchange (KRX) listed firms. Unlike static scoring models (Altman Z-score, logistic regression), survival analysis explicitly handles **censored observations** — firms still listed at the end of the observation window — and models time-to-event rather than binary outcomes.

### Key Findings

| Finding | Result |
|---------|--------|
| Sample | 365 KRX firms (2000–2023), 43.3% event rate |
| KOSPI vs. KOSDAQ delisting hazard | Log-rank p = 0.001 (significant) |
| Primary predictor | `momentum_12m` HR = 0.496 (p = 0.001) |
| Secondary predictor | `price_volatility` HR = 1.827 (p = 0.004) |
| Size effect | `log_total_assets` HR = 0.857 (p = 0.012) |
| Best model | Weibull AFT with ancillary scale (AIC = 1620.6) |
| Model discrimination | C-index = 0.738 (Cox PH) / 0.739 (Weibull AFT) |
| Heteroscedasticity | ΔAIC = 318.1 (KOSPI/KOSDAQ σ differ significantly) |

---

## Project Structure

```
survival-analysis-finance/
├── notebooks/
│   ├── 01_eda_km.ipynb       # Phase 1: EDA + Kaplan-Meier curves
│   ├── 02_cox_ph.ipynb       # Phase 2: Cox PH + Stratified Cox
│   ├── 03_aft_model.ipynb    # Phase 3: AFT models + heteroscedasticity
│   └── 04_paper.ipynb        # Phase 4: Academic paper output (Tables 1–7, Figures 1–2)
├── src/
│   ├── data/
│   │   ├── build_dataset.py  # Real KRX data via DART API + FinanceDataReader
│   │   ├── synthetic.py      # Synthetic Korean corporate data (fallback)
│   │   ├── dart.py           # DART API wrapper
│   │   └── krx.py            # FinanceDataReader wrapper
│   ├── models/
│   │   ├── cox_ph.py         # CoxPHFitter wrapper
│   │   ├── aft.py            # Weibull / LogNormal / LogLogistic AFT
│   │   └── kaplan_meier.py   # KM estimator + log-rank test
│   └── visualization/
│       └── plots.py          # Publication-quality figure helpers
├── data/
│   ├── sample/krx_sample.csv # Synthetic 3,000-firm dataset (for demo)
│   └── processed/            # Real DART data (gitignored — requires API key)
├── figures/                  # Generated charts (KM curves, HR plots, etc.)
└── tests/
    └── test_synthetic.py     # Unit tests for data generation
```

---

## Survival Framework

| Component | Definition |
|-----------|------------|
| **T** | `duration_months` — months from listing date to delisting or Dec 2023 |
| **δ** | `event = 1` (상장폐지 / delisted), `event = 0` (censored / still listed) |
| **Window** | January 2000 – December 2023 (276 months) |
| **Data source** | DART 전자공시시스템 (financial statements) + FinanceDataReader (prices) |

### Covariates

| Variable | Description | Expected Effect |
|----------|-------------|-----------------|
| `debt_ratio` | 부채/자산 × 100 (%) | ↑ hazard |
| `roa` | 당기순이익/총자산 × 100 (%) | ↓ hazard |
| `current_ratio` | 유동자산/유동부채 × 100 (%) | ↓ hazard |
| `log_total_assets` | log(총자산, KRW M) | ↓ hazard |
| `price_volatility` | Annualized return std dev | ↑ hazard |
| `momentum_12m` | 12-month price return | ↓ hazard (distress signal) |
| `market` | KOSPI / KOSDAQ | KOSDAQ ↑ hazard |

---

## Methods

### 1. Kaplan-Meier Estimator
Non-parametric survival function estimation and log-rank tests for group comparison.

### 2. Cox Proportional Hazards
$$h(t \mid \mathbf{x}) = h_0(t) \cdot \exp(\boldsymbol{\beta}^\top \mathbf{x})$$
Semi-parametric; hazard ratios are the key output. Includes stratified Cox for `market` (which violates the PH assumption).

### 3. Accelerated Failure Time
$$\log T_i = \boldsymbol{\beta}^\top \mathbf{x}_i + \sigma \varepsilon_i$$
Distributions compared by AIC: Weibull, Log-Normal, Log-Logistic. Weibull with ancillary (heteroscedastic) scale fits best.

---

## Quick Start

### 1. Setup

```bash
git clone https://github.com/jjuunnii98/survival-analysis-finance.git
cd survival-analysis-finance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run with synthetic data (no API key needed)

```bash
jupyter notebook notebooks/01_eda_km.ipynb
```

Notebooks auto-fallback to `data/sample/krx_sample.csv` (3,000 synthetic firms) when real data is unavailable.

### 3. Collect real DART data (optional)

Register a free API key at [opendart.fss.or.kr](https://opendart.fss.or.kr/intro/main.do), then:

```bash
echo "DART_API_KEY=your_key_here" > .env
python -m src.data.build_dataset --sample 600
```

### 4. Run all notebooks in order

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_km.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_cox_ph.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_aft_model.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_paper.ipynb
```

---

## Results Preview

**Figure 1 — Kaplan-Meier: KOSPI vs. KOSDAQ**

![KM by Market](figures/km_by_market.png)

**Figure 2 — Cox PH Hazard Ratios**

![Cox HR](figures/cox_hr.png)

---

## Dependencies

```
lifelines>=0.30
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
FinanceDataReader>=0.9
opendartreader>=0.7
pyarrow>=12.0
tqdm
```

---

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187–202.
- Shumway, T. (2001). Forecasting bankruptcy more accurately: A simple hazard model. *Journal of Business*, 74(1), 101–124.
- Duffie, D., Saita, L., & Wang, K. (2007). Multi-period corporate default prediction. *Journal of Financial Economics*, 83(3), 635–665.
- Kalbfleisch, J. D., & Prentice, R. L. (2002). *The Statistical Analysis of Failure Time Data* (2nd ed.). Wiley.
