# Survival Analysis of Corporate Delisting Risk in the Korean Stock Market

**Trading Suspensions, Stock Prices, and Accounting Data for KOSPI and KOSDAQ Firms, 2016–2023**

**Author**: 송준영 (Junyeong Song), Yonsei University  
**Working Paper** — first version April 2026, revised December 2026

[![SSRN](https://img.shields.io/badge/SSRN-Working%20Paper-blue)](https://papers.ssrn.com/abstract=6656258)  
**Paper**: https://papers.ssrn.com/abstract=6656258

> **The December 2026 revision replaces the April 2026 results.** The first version had errors in its sample, event dates and variable timing. Appendix A of the paper lists each error and the conclusions that are withdrawn. Notebooks 01–03 and the figures they produce belong to the April version and are kept only as a record.

---

## Overview

Distressed Korean firms usually stop trading long before they are delisted. This project models the **start of the trading suspension that ends in a distress delisting**, using only the prices and annual reports available at each year-end.

### Key Findings

| Finding | Result |
|---------|--------|
| Sample | 13,192 firm-years, 2,292 KOSPI and KOSDAQ firms (mostly non-financial) |
| Events | 120 suspensions leading to a distress delisting, each within one year of a year-end |
| Return volatility | HR = 3.55 per SD (p < 0.001) |
| 12-month return | HR = 0.48 per SD (p < 0.001) |
| KOSPI vs. KOSDAQ | HR = 0.45 (p = 0.011) |
| Size, leverage, ROA, liquidity | Not significant at the 5% level once prices are included |
| Out of sample (2016–2019 → 2020–2022) | AUC = 0.88, 95% CI [0.83, 0.92] |

The two price results also hold for any suspension of 60 or more trading days, an outcome that does not depend on knowing which firms were later delisted.

![Hazard ratios under two definitions of the event](figures/paper_fig2_hazard_ratios.png)

---

## Project Structure

```
survival-analysis-finance/
├── notebooks/
│   ├── 04_paper.ipynb        # The paper: text, Tables 1–6, Figures 1–2
│   ├── paper_draft.html      # Rendered paper
│   └── 01–03                 # April 2026 version (superseded)
├── src/
│   ├── data/build_cohort.py  # Year-end panel from KRX lists, prices and DART filings
│   └── models/panel.py       # Cox models and out-of-sample evaluation
├── figures/
└── tests/
```

---

## Design

| Component | Definition |
|-----------|------------|
| **Observation** | A firm listed and trading on 31 December of a year from 2016 to 2022 |
| **Event** | First day of the suspension that ended in a distress delisting |
| **Follow-up** | One year; mergers and voluntary exits are censored |
| **Prices** | The 12 months before the observation date |
| **Accounts** | Annual report for the previous fiscal year, as filed by the observation date |
| **Model** | Cox model stratified by year, with standard errors clustered by firm |

---

## Reproducing the Paper

The panel itself is not distributed. To build it, register for a free API key at [opendart.fss.or.kr](https://opendart.fss.or.kr/intro/main.do) and set `DART_API_KEY` in your environment or in a `.env` file at the project root.

```bash
git clone https://github.com/jjuunnii98/survival-analysis-finance.git
cd survival-analysis-finance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pyarrow

for step in universe prices financials originals halts followup assemble; do
    python -m src.data.build_cohort $step
done
jupyter nbconvert --to notebook --execute --inplace notebooks/04_paper.ipynb
python -m pytest tests
```

KRX lists and DART filings change over time, so a later rebuild can differ slightly from the published numbers.

---

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.
- Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. *Journal of Finance*, 63(6), 2899–2939.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187–202.
- Duffie, D., Saita, L., & Wang, K. (2007). Multi-period corporate default prediction with stochastic covariates. *Journal of Financial Economics*, 83(3), 635–665.
- Lane, W. R., Looney, S. W., & Wansley, J. W. (1986). An application of the Cox proportional hazards model to bank failure. *Journal of Banking and Finance*, 10(4), 511–531.
- Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy. *Journal of Accounting Research*, 18(1), 109–131.
- Shumway, T. (2001). Forecasting bankruptcy more accurately: A simple hazard model. *Journal of Business*, 74(1), 101–124.
