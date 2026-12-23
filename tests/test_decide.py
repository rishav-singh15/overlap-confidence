"""The Move, Test first and Hold rules, on cases small enough to check by eye."""

import numpy as np
import pytest

from src.decide import (
    HOLD,
    MOVE,
    NEVER_MOVE,
    NO_MOVE,
    TEST_FIRST,
    headline,
    tune_threshold,
    upper_limit,
    verdicts,
)


@pytest.mark.parametrize(
    "p_gain, mean_gain, p_worth, expected",
    [
        (0.94, 3.2, 0.85, MOVE),
        (0.93, 0.4, 0.10, HOLD),  # sure, but too small to bother
        (0.78, 2.9, 0.66, TEST_FIRST),  # promising, not proven
        (0.30, -1.8, 0.15, HOLD),
    ],
)
def test_the_four_examples(p_gain, mean_gain, p_worth, expected):
    assert verdicts(p_gain, mean_gain, p_worth, tau=0.90) == expected


def test_upper_limit_needs_real_evidence():
    assert upper_limit(0, 29) == pytest.approx(0.098, abs=0.0005)  # passes 10%
    assert upper_limit(0, 28) == pytest.approx(0.101, abs=0.0005)  # does not
    for wrong, enough in [(1, 46), (3, 76), (5, 103), (10, 167)]:
        assert upper_limit(wrong, enough) <= 0.10 < upper_limit(wrong, enough - 1)
    assert upper_limit(0, 0) == 1.0


def test_headline_is_the_larger_of_two_moves():
    p_gain = np.array([[0.95, 0.99, 0.50], [0.10, 0.20, 0.30]])
    mean_gain = np.array([[4.0, 2.0, 9.0], [1.0, 2.0, 3.0]])
    assert headline(p_gain, mean_gain, 0.90).tolist() == [0, NO_MOVE]


def test_tuning_finds_the_lowest_safe_threshold():
    """200 companies, one shift each. Claims of 0.80 are often wrong, 0.95 never is."""
    p_gain = np.r_[np.full(100, 0.80), np.full(100, 0.95)][:, None]
    mean_gain = np.full((200, 1), 5.0)
    true_gain = np.r_[np.full(50, -1.0), np.full(150, 1.0)][:, None]
    tuned = tune_threshold(p_gain, mean_gain, true_gain)
    assert tuned["tau"] == 0.85  # the first threshold that shuts out the 0.80 claims
    assert (tuned["moves"], tuned["wrong"]) == (100, 0)


def test_hopeless_scores_mean_never_move():
    p_gain, mean_gain = np.full((300, 20), 0.9999), np.full((300, 20), 5.0)
    tuned = tune_threshold(p_gain, mean_gain, true_gain=-mean_gain)
    assert tuned["tau"] == NEVER_MOVE
    assert (headline(p_gain, mean_gain, tuned["tau"]) == NO_MOVE).all()
