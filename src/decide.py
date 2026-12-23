"""The rules that turn scored shifts into Move, Test first or Hold, and set the threshold.

Every function works on arrays whose last axis holds the 20 shifts of one company, so
the same code handles one company or thousands.
"""

import numpy as np
from scipy import stats

from src import config as c

MOVE, TEST_FIRST, HOLD = "Move", "Test first", "Hold"
NO_MOVE = -1  # what `headline` returns for a company with no Move
NEVER_MOVE = np.inf  # a threshold no probability can reach


def verdicts(p_gain, mean_gain, p_worth, tau, test_level=c.TEST_FIRST_LEVEL):
    """One verdict per shift. Two questions, asked in order.

    1. Is a gain likely enough, and big enough to bother? Then Move.
    2. If not, is there a fair chance the gain is worth having? Then Test first.
    Everything else is Hold.
    """
    move = _is_move(p_gain, mean_gain, tau)
    test = ~move & (np.asarray(p_worth) >= test_level)
    return np.select([move, test], [MOVE, TEST_FIRST], HOLD)


def headline(p_gain, mean_gain, tau):
    """The one shift a company would act on: the Move with the largest expected gain.

    Returns its position among the 20 shifts, or NO_MOVE.
    """
    move = _is_move(p_gain, mean_gain, tau)
    best = np.where(move, mean_gain, -np.inf).argmax(axis=-1)
    return np.where(move.any(axis=-1), best, NO_MOVE)


def _is_move(p_gain, mean_gain, tau):
    enough_confidence = np.asarray(p_gain) >= tau
    enough_gain = np.asarray(mean_gain) >= c.MIN_WORTHWHILE_GAIN
    return enough_confidence & enough_gain


def count_wrong(choice, true_gain):
    """How many companies acted, and how many of those moves truly gain nothing."""
    acted = choice != NO_MOVE
    chosen_gain = np.take_along_axis(true_gain, choice[:, None], axis=1)[:, 0]
    return int(acted.sum()), int((acted & (chosen_gain <= 0)).sum())


def upper_limit(wrong, moves):
    """95% upper limit on the true error, so that a lucky small sample cannot pass."""
    if wrong >= moves:
        return 1.0
    return float(stats.beta.ppf(c.UPPER_LIMIT_LEVEL, wrong + 1, moves - wrong))


def tune_threshold(p_gain, mean_gain, true_gain):
    """The lowest threshold whose error is safely at or below 10%.

    If none qualifies the answer is NEVER_MOVE. That is a valid answer, not a bug.
    """
    for tau in c.TAU_GRID:
        moves, wrong = count_wrong(headline(p_gain, mean_gain, tau), true_gain)
        limit = upper_limit(wrong, moves)
        if limit <= c.TARGET_ERROR:
            return {"tau": tau, "moves": moves, "wrong": wrong, "upper_limit": limit}
    return {"tau": NEVER_MOVE, "moves": 0, "wrong": 0, "upper_limit": np.nan}
