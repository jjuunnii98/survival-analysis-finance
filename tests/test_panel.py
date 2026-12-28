import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.models.panel import FULL, auc, fit, out_of_sample, standardize


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    n = 6000
    d = pd.DataFrame(rng.normal(size=(n, len(FULL))), columns=FULL)
    d["KOSPI"] = rng.integers(0, 2, n)
    d["stock_code"] = np.arange(n) % 1000
    d["landmark"] = 2016 + np.arange(n) // 1000
    t = rng.exponential(12 / (0.03 * np.exp(d["price_volatility"] - 0.7 * d["momentum_12m"])))
    d["event_halt"] = (t < 12).astype(int)
    d["halt_duration_months"] = np.minimum(t, 12)
    return d


def test_fit_matches_statsmodels(panel):
    m = fit(panel)
    z = standardize(panel, FULL)
    ref = sm.PHReg(z["halt_duration_months"], z[FULL].astype(float), status=z["event_halt"],
                   strata=z["landmark"], ties="efron").fit(disp=0)
    np.testing.assert_allclose(m.params_[FULL], ref.params, atol=1e-3)
    assert m.params_["price_volatility"] == pytest.approx(1.0, abs=0.2)


def test_auc():
    assert auc([0, 0, 1, 1], [1, 2, 3, 4]) == 1
    assert auc([0, 1], [1, 1]) == 0.5


def test_out_of_sample_ignores_test_moments(panel):
    shifted = panel.copy()
    late = shifted["landmark"] > 2019
    shifted.loc[late, "price_volatility"] += 100  # must not change the training fit
    a, b = (fit(x[x["landmark"] <= 2019]).params_ for x in (panel, shifted))
    pd.testing.assert_series_equal(a, b)
    r = out_of_sample(panel, FULL, draws=20)
    assert 0.6 < r["AUC"] <= 1 and r["lower"] <= r["AUC"] <= r["upper"]
