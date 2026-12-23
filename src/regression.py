"""Model 1, the simple regression, and the reference version that is given the true curves.

Both are ordinary least squares with 8 coefficients: intercept, two season terms and
five channels. The only difference is which carryover and saturation they assume.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from src import config as c
from src.curves import FROM, TO, adstock, beta_to_roi, saturation, shift_weights


@dataclass
class Fit:
    beta: np.ndarray  # five channel coefficients. They may be negative
    cov: np.ndarray  # their 5 x 5 covariance matrix
    dof: int  # weeks minus coefficients: 156 - 8 = 148
    lam: np.ndarray  # the saturation the model assumed
    coef: np.ndarray  # all 8 coefficients
    residuals: np.ndarray


def design_matrix(company, alpha, lam):
    channels = saturation(adstock(company.spend_index, alpha), lam)
    return np.column_stack([np.ones(len(channels)), company.season, channels])


def fit_regression(company, alpha=None, lam=None):
    """Least squares. With no curves given, every channel gets the same assumed curve."""
    alpha = np.full(5, c.ASSUMED_CARRYOVER) if alpha is None else np.asarray(alpha)
    lam = np.full(5, c.ASSUMED_LAMBDA) if lam is None else np.asarray(lam)
    x = design_matrix(company, alpha, lam)
    y = company.sales_index

    inverse = np.linalg.inv(x.T @ x)
    coef = inverse @ x.T @ y
    residuals = y - x @ coef
    dof = len(y) - x.shape[1]
    cov = inverse * (residuals @ residuals / dof)
    return Fit(coef[3:], cov[3:, 3:], dof, lam, coef, residuals)


def fit_reference(company):
    """The same regression, handed the true carryover and saturation.

    Nobody has these in real life. It separates weak data (still present here) from
    wrong curves (absent here).
    """
    return fit_regression(company, company.truth.alpha, company.truth.lam)


def score_shifts(fit):
    """Expected gain and claimed confidence for each of the 20 shifts.

    The gain is a weighted sum of two coefficients, so its standard error is exact.
    p_gain is the confidence that the gain is above zero, p_worth that it is at least
    £1k a week. Strictly these are confidence levels, not chances of being right.
    """
    lost, won = shift_weights(fit.lam)
    gain = fit.beta[FROM] * lost + fit.beta[TO] * won
    variance = (
        lost**2 * fit.cov[FROM, FROM]
        + won**2 * fit.cov[TO, TO]
        + 2 * lost * won * fit.cov[FROM, TO]
    )
    se = np.sqrt(variance)
    return {
        "p_gain": stats.t.cdf(gain / se, fit.dof),
        "mean_gain": gain,
        "p_worth": stats.t.cdf((gain - c.MIN_WORTHWHILE_GAIN) / se, fit.dof),
    }


def roi_intervals(fit, level=0.90):
    """Estimated ROI per channel with its 90% interval."""
    roi = beta_to_roi(fit.beta, fit.lam)
    se = beta_to_roi(np.sqrt(np.diag(fit.cov)), fit.lam)
    reach = stats.t.ppf(0.5 + level / 2, fit.dof) * se
    return {"roi_mean": roi, "roi_low": roi - reach, "roi_high": roi + reach}
