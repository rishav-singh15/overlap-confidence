"""How good were the decisions? Error rates, gain captured, calibration and coverage.

A "grid" is a dict of arrays with one row per company and one column per shift:
p_gain, mean_gain, p_worth and true_gain.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config as c
from src.decide import NO_MOVE, headline

TOO_FEW = "too few to judge"
GRID_COLUMNS = ["p_gain", "mean_gain", "p_worth", "true_gain"]


def to_grid(scores):
    """Reshape the rows of one model at one overlap into companies x 20 shifts."""
    order = scores["from"].map(c.CHANNELS.index) * 5 + scores["to"].map(c.CHANNELS.index)
    rows = scores.assign(order=order).sort_values(["dataset", "order"])
    companies = rows["dataset"].nunique()
    if len(rows) != companies * len(c.SHIFTS):
        raise ValueError("Expected exactly 20 shifts for every company")
    return {name: rows[name].to_numpy().reshape(companies, -1) for name in GRID_COLUMNS}


def binomial_interval(hits, trials, level=0.95):
    """Exact (Clopper-Pearson) interval for a share."""
    if trials == 0:
        return np.nan, np.nan
    tail = (1 - level) / 2
    low = 0.0 if hits == 0 else stats.beta.ppf(tail, hits, trials - hits + 1)
    high = 1.0 if hits == trials else stats.beta.ppf(1 - tail, hits + 1, trials - hits)
    return float(low), float(high)


def _chosen(grid, choice, name):
    """The value of one column at each company's chosen shift, for companies that acted."""
    acted = choice != NO_MOVE
    return grid[name][acted, choice[acted]]


def error_rates(grid, choice):
    """Action rate, claimed error and actual error of the headline moves.

    With fewer than 30 moves the error is left blank and the note says why.
    """
    companies = len(choice)
    true_gain = _chosen(grid, choice, "true_gain")
    moves, wrong = len(true_gain), int((true_gain <= 0).sum())
    action_low, action_high = binomial_interval(moves, companies)
    result = {
        "companies": companies,
        "moves": moves,
        "wrong": wrong,
        "action_rate": moves / companies,
        "action_low": action_low,
        "action_high": action_high,
        "claimed_error": np.nan,
        "actual_error": np.nan,
        "actual_low": np.nan,
        "actual_high": np.nan,
        "gap": np.nan,
        "gap_low": np.nan,
        "gap_high": np.nan,
        "wrong_per_100": 100 * wrong / companies,
        "note": "",
    }
    if moves < c.MIN_MOVES_TO_JUDGE:
        result["note"] = TOO_FEW
        return result
    claimed = float((1 - _chosen(grid, choice, "p_gain")).mean())
    low, high = binomial_interval(wrong, moves)
    result.update(
        claimed_error=claimed,
        actual_error=wrong / moves,
        actual_low=low,
        actual_high=high,
        gap=wrong / moves - claimed,
        gap_low=low - claimed,
        gap_high=high - claimed,
    )
    return result


def gain_per_company(grid, choice):
    """True gain earned by each company, and the most it could have earned."""
    earned = np.zeros(len(choice))
    earned[choice != NO_MOVE] = _chosen(grid, choice, "true_gain")
    possible = grid["true_gain"].max(axis=1).clip(min=0)
    return earned, possible


def gain_captured(grid, choice):
    """Total true gain earned, as a share of what perfect knowledge would have earned.

    A company that does not act earns zero. Bad moves can push the total below zero.
    """
    earned, possible = gain_per_company(grid, choice)
    return float(earned.sum() / possible.sum())


def bootstrap_interval(grid, choice, level=0.95):
    """Interval for gain captured. It resamples whole companies, because the 20 shifts
    inside one company are related."""
    earned, possible = gain_per_company(grid, choice)
    rng = np.random.default_rng(c.BOOTSTRAP_SEED)
    picks = rng.integers(0, len(earned), (c.BOOTSTRAP_SAMPLES, len(earned)))
    shares = earned[picks].sum(axis=1) / possible[picks].sum(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(shares, [tail, 1 - tail])
    return float(low), float(high)


def score_choice(grid, choice):
    """Every headline metric for one set of choices, in one row."""
    row = error_rates(grid, choice)
    low, high = bootstrap_interval(grid, choice)
    row.update(gain_captured=gain_captured(grid, choice), gain_low=low, gain_high=high)
    return row


def always_act(grid):
    """The reference line that never refuses: take the largest estimated gain."""
    return grid["mean_gain"].argmax(axis=1)


def perfect_knowledge(grid):
    """The other reference line: take the best true gain, or stay put if none is above zero."""
    best = grid["true_gain"].argmax(axis=1)
    return np.where(grid["true_gain"].max(axis=1) > 0, best, NO_MOVE)


def trade_off_curve(grid, taus=c.TAU_GRID):
    """The headline metrics at every threshold, not only at 90%."""
    rows = []
    for tau in taus:
        choice = headline(grid["p_gain"], grid["mean_gain"], tau)
        rows.append({"tau": tau, **error_rates(grid, choice)})
        rows[-1]["gain_captured"] = gain_captured(grid, choice)
    return pd.DataFrame(rows)


def calibration_table(p_gain, true_gain, bands=10):
    """Of the shifts claimed at about X%, how many truly gain?

    Uses every shift, so it works even when the model rarely acts.
    """
    p, truth = np.ravel(p_gain), np.ravel(true_gain) > 0
    band = np.minimum((p * bands).astype(int), bands - 1)
    rows = []
    for b in range(bands):
        inside = band == b
        if inside.any():
            rows.append(
                {
                    "band_low": b / bands,
                    "band_high": (b + 1) / bands,
                    "claimed": p[inside].mean(),
                    "actual": truth[inside].mean(),
                    "count": int(inside.sum()),
                }
            )
    return pd.DataFrame(rows)


def roi_coverage(roi_rows):
    """How often the 90% ROI interval contains the true ROI."""
    inside = roi_rows["true_roi"].between(roi_rows["roi_low"], roi_rows["roi_high"])
    low, high = binomial_interval(int(inside.sum()), len(inside))
    return {
        "companies": len(inside),
        "coverage": float(inside.mean()),
        "coverage_low": low,
        "coverage_high": high,
        "typical_width": float((roi_rows["roi_high"] - roi_rows["roi_low"]).median()),
    }
