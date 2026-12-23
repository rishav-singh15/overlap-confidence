"""The regression: correct arithmetic, and honest intervals when it knows the curves."""

from dataclasses import replace

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

from src import config as c
from src.curves import adstock, saturation
from src.regression import (
    design_matrix,
    fit_reference,
    fit_regression,
    roi_intervals,
    score_shifts,
)
from src.simulate import make_company


def without_noise(company):
    """The same company with the sales noise removed."""
    t = company.truth
    media = saturation(adstock(company.spend_index, t.alpha), t.lam) @ t.beta
    sales = c.BASE_SALES * (t.intercept + company.season @ t.season + media)
    return replace(company, sales=sales)


def test_no_noise_recovers_the_truth():
    company = without_noise(make_company(1, 0, 0.8))
    assert fit_reference(company).beta == pytest.approx(company.truth.beta, abs=1e-8)


def test_same_answer_as_numpy_and_statsmodels():
    company = make_company(1, 1, 0.8)
    x = design_matrix(company, np.full(5, 0.5), np.full(5, 1.5))
    fit = fit_regression(company)
    assert np.allclose(fit.coef, np.linalg.lstsq(x, company.sales_index, rcond=None)[0])
    reference = sm.OLS(company.sales_index, x).fit()
    assert np.allclose(fit.cov, reference.cov_params()[3:, 3:])
    assert fit.dof == reference.df_resid == 148


def test_shift_confidence_matches_statsmodels():
    """The error bar of a gain, against a t-test of the same weighted sum."""
    company = make_company(1, 2, 0.8)
    fit = fit_regression(company)
    x = design_matrix(company, np.full(5, 0.5), np.full(5, 1.5))
    step = c.SHIFT_SIZE / c.PLANNED_SPEND
    for position, (a, b) in enumerate(c.SHIFTS):
        weights = np.zeros(8)
        weights[3 + a] = c.BASE_SALES * (saturation(1 - step[a], 1.5) - saturation(1, 1.5))
        weights[3 + b] = c.BASE_SALES * (saturation(1 + step[b], 1.5) - saturation(1, 1.5))
        test = sm.OLS(company.sales_index, x).fit().t_test(weights)
        expected = stats.t.cdf(np.squeeze(test.tvalue), 148)
        assert score_shifts(fit)["p_gain"][position] == pytest.approx(expected)


def test_intervals_are_honest_when_the_curves_are_true():
    """90% intervals should contain the true ROI 88% to 92% of the time, even at high
    overlap. Later failures therefore come from how confidence is used, not from a bug."""
    for overlap in (0.0, 0.95):
        inside = []
        for dataset in range(2000):
            company = make_company(77, dataset, overlap)
            bands = roi_intervals(fit_reference(company))
            true_roi = company.truth.roi
            inside.append((bands["roi_low"] <= true_roi) & (true_roi <= bands["roi_high"]))
        assert 0.88 <= np.mean(inside) <= 0.92
