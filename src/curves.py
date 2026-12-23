"""The formulas: carryover, saturation, return on spend, and the true gain of a shift.

Units. Spend is divided by the channel's planned weekly spend, so 1.0 is "a normal
week". Sales are divided by base sales (500), so 1.0 is "a normal week of sales
without marketing". Only `shift_gain` returns pounds: £k of sales per week.
"""

import numpy as np

from src.config import ADSTOCK_WEEKS, BASE_SALES, PLANNED_SPEND, SHIFT_SIZE, SHIFTS

FROM = np.array([a for a, _ in SHIFTS])
TO = np.array([b for _, b in SHIFTS])


def adstock(spend, alpha, weeks=ADSTOCK_WEEKS):
    """Carryover: a weighted average of this week's spend and the seven weeks before.

    spend has one row per week and one column per channel. alpha is the share of an
    effect that survives into the next week, one value per channel. Spend before
    week 1 counts as zero, the same convention PyMC-Marketing uses.
    """
    spend = np.asarray(spend, dtype=float)
    lags = np.arange(weeks)
    weights = np.power.outer(np.asarray(alpha, dtype=float), lags)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    carried = np.zeros_like(spend)
    for lag in lags:
        carried[lag:] += weights[..., lag] * spend[: len(spend) - lag]
    return carried


def saturation(x, lam):
    """Diminishing returns: 0 at no spend, close to 1 at very high spend."""
    decay = np.exp(-np.asarray(lam) * np.asarray(x))
    return (1 - decay) / (1 + decay)


def roi_to_beta(roi, lam):
    """Turn a return on spend at the normal spend level into a channel strength."""
    return np.asarray(roi) * PLANNED_SPEND / (BASE_SALES * saturation(1.0, lam))


def beta_to_roi(beta, lam):
    """The reverse: sales earned per £1 spent at the normal spend level."""
    return BASE_SALES * np.asarray(beta) * saturation(1.0, lam) / PLANNED_SPEND


def shift_weights(lam):
    """How much each channel's curve moves in each shift, in £k per unit of beta.

    Returns (lost, won), both with one value per shift. Splitting the gain this way
    is what lets the regression attach an exact error bar to it.
    """
    lam = np.asarray(lam, dtype=float)
    step = SHIFT_SIZE / PLANNED_SPEND
    now = saturation(1.0, lam)
    lost = BASE_SALES * (saturation(1.0 - step, lam) - now)
    won = BASE_SALES * (saturation(1.0 + step, lam) - now)
    return lost[..., FROM], won[..., TO]


def shift_gain(beta, lam):
    """Change in weekly sales (£k) from moving £4k a week from one channel to another.

    beta and lam hold the five channels in their last axis. The result holds the 20
    shifts in its last axis, in the order of config.SHIFTS. Total spend stays the
    same, so its cost cancels. With steady spend the carryover cancels too.
    """
    beta = np.asarray(beta, dtype=float)
    lost, won = shift_weights(lam)
    return beta[..., FROM] * lost + beta[..., TO] * won
