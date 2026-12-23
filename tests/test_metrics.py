"""The metrics, checked on tables small enough to work out by hand."""

import numpy as np
import pandas as pd
import pytest

from src import config as c
from src.decide import NO_MOVE
from src.metrics import (
    TOO_FEW,
    always_act,
    binomial_interval,
    bootstrap_interval,
    calibration_table,
    error_rates,
    gain_captured,
    perfect_knowledge,
    roi_coverage,
    to_grid,
    trade_off_curve,
)

# Five companies with two possible shifts each.
GRID = {
    "p_gain": np.array([[0.95, 0.10], [0.92, 0.50], [0.91, 0.20], [0.60, 0.30], [0.97, 0.93]]),
    "mean_gain": np.array([[4.0, -4.0], [3.0, 1.0], [2.0, -2.0], [1.5, -1.0], [2.0, 6.0]]),
    "true_gain": np.array([[5.0, -6.0], [-2.0, 1.0], [3.0, -4.0], [4.0, -5.0], [1.0, 7.0]]),
}
# At a threshold of 0.90 companies 1, 2, 3 and 5 act, on shifts 1, 1, 1 and 2.
CHOICE = np.array([0, 0, 0, NO_MOVE, 1])


def test_error_rates_by_hand(monkeypatch):
    monkeypatch.setattr(c, "MIN_MOVES_TO_JUDGE", 1)
    result = error_rates(GRID, CHOICE)
    assert (result["companies"], result["moves"], result["wrong"]) == (5, 4, 1)
    assert result["action_rate"] == pytest.approx(4 / 5)
    assert result["actual_error"] == pytest.approx(1 / 4)
    assert result["claimed_error"] == pytest.approx((0.05 + 0.08 + 0.09 + 0.07) / 4)
    assert result["gap"] == pytest.approx(0.25 - 0.0725)
    assert result["wrong_per_100"] == pytest.approx(20)


def test_gain_captured_by_hand():
    # Earned 5 - 2 + 3 + 0 + 7 = 13. The best possible is 5 + 1 + 3 + 4 + 7 = 20.
    assert gain_captured(GRID, CHOICE) == pytest.approx(13 / 20)


def test_reference_lines():
    never = np.full(5, NO_MOVE)
    assert gain_captured(GRID, perfect_knowledge(GRID)) == pytest.approx(1)
    assert gain_captured(GRID, never) == 0
    assert always_act(GRID).tolist() == [0, 0, 0, 0, 1]


def test_fewer_than_30_moves_gives_no_percentage():
    result = error_rates(GRID, CHOICE)
    assert result["note"] == TOO_FEW
    assert np.isnan(result["actual_error"])
    assert result["moves"] == 4  # the count is still reported


def test_trade_off_curve_matches_error_rates(monkeypatch):
    monkeypatch.setattr(c, "MIN_MOVES_TO_JUDGE", 1)
    curve = trade_off_curve(GRID, taus=[0.60, 0.90]).set_index("tau")
    assert curve.loc[0.60, "moves"] == 5
    assert curve.loc[0.90, "actual_error"] == pytest.approx(1 / 4)
    assert curve.loc[0.90, "gain_captured"] == pytest.approx(13 / 20)


def test_calibration_table_by_hand():
    table = calibration_table(GRID["p_gain"], GRID["true_gain"]).set_index("band_low")
    top = table.loc[0.9]  # claims of 0.95, 0.92, 0.91, 0.97 and 0.93, four of them right
    assert top["count"] == 5
    assert top["claimed"] == pytest.approx(0.936)
    assert top["actual"] == pytest.approx(4 / 5)
    assert table["count"].sum() == 10


def test_binomial_interval_known_values():
    assert binomial_interval(0, 10) == pytest.approx((0, 0.3085), abs=0.0001)
    assert binomial_interval(5, 10) == pytest.approx((0.1871, 0.8129), abs=0.0001)
    assert binomial_interval(10, 10)[1] == 1


def test_bootstrap_interval_contains_the_estimate():
    low, high = bootstrap_interval(GRID, CHOICE)
    assert low <= 13 / 20 <= high


def test_roi_coverage_by_hand():
    rows = pd.DataFrame(
        {"true_roi": [1, 2, 3, 4], "roi_low": [0, 2.5, 2, 3], "roi_high": [2, 3, 4, 5]}
    )
    assert roi_coverage(rows)["coverage"] == pytest.approx(3 / 4)


def test_to_grid_restores_the_shift_order():
    rows = pd.DataFrame(
        [
            dict(zip(["dataset", "from", "to"], (d, c.CHANNELS[a], c.CHANNELS[b])))
            | dict(p_gain=d * 100 + i, mean_gain=0, p_worth=0, true_gain=0)
            for d in range(3)
            for i, (a, b) in enumerate(c.SHIFTS)
        ]
    )
    grid = to_grid(rows.sample(frac=1, random_state=0))
    assert np.array_equal(grid["p_gain"], np.arange(3)[:, None] * 100 + np.arange(20))
    with pytest.raises(ValueError):
        to_grid(rows.iloc[1:])
