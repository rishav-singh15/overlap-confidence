"""The synthetic companies: repeatable, separate, and as overlapped as promised."""

import numpy as np
import pytest

from src import config as c
from src.simulate import (
    company_from_batch,
    make_company,
    make_spend,
    random_stream,
    vif,
)


def test_same_numbers_same_company():
    one, two = make_company(1, 17, 0.8), make_company(1, 17, 0.8)
    assert np.array_equal(one.spend, two.spend)
    assert np.array_equal(one.sales, two.sales)
    assert np.array_equal(one.truth.gains, two.truth.gains)


def test_different_batches_share_nothing():
    calibration = [company_from_batch("calibration", d, 0.8) for d in range(300)]
    test = [company_from_batch("test", d, 0.8) for d in range(300)]
    first_weeks = [tuple(co.spend[0]) for co in calibration + test]
    returns = [tuple(co.truth.roi) for co in calibration + test]
    assert len(set(first_weeks)) == 600
    assert len(set(returns)) == 600


def test_random_streams_are_separate():
    first_draws = {
        random_stream(seed, dataset, name).standard_normal()
        for seed in (1, 2)
        for dataset in range(50)
        for name in ("truth", "spend", "demand", "noise")
    }
    assert len(first_draws) == 2 * 50 * 4


@pytest.mark.parametrize("overlap, expected", [(0.0, 1.0), (0.8, 4.0), (0.95, 16.0)])
def test_overlap_gives_the_promised_vif(overlap, expected):
    spend = make_spend(np.random.default_rng(0), overlap, weeks=20_000)
    assert vif(np.log(spend)).mean() == pytest.approx(expected, rel=0.05)


def test_overlap_and_demand_leave_the_truth_alone():
    base = make_company(5, 3, 0.0)
    for other in (make_company(5, 3, 0.95), make_company(5, 3, 0.8, hidden_demand=True)):
        assert np.array_equal(base.truth.roi, other.truth.roi)
        assert np.array_equal(base.truth.alpha, other.truth.alpha)
        assert np.array_equal(base.truth.season, other.truth.season)


def test_hidden_demand_does_not_change_the_overlap():
    weeks = 100_000
    plain = make_company(5, 3, 0.8, weeks=weeks)
    hidden = make_company(5, 3, 0.8, hidden_demand=True, weeks=weeks)
    pairs = np.triu_indices(5, 1)
    before = np.corrcoef(np.log(plain.spend), rowvar=False)[pairs]
    after = np.corrcoef(np.log(hidden.spend), rowvar=False)[pairs]
    assert before == pytest.approx(0.8, abs=0.02)
    assert after == pytest.approx(0.8, abs=0.02)


def test_average_spend_matches_the_plan():
    spend = make_company(5, 3, 0.8, weeks=100_000).spend
    assert spend.mean(axis=0) == pytest.approx(c.PLANNED_SPEND, rel=0.03)


def test_returns_are_drawn_as_described():
    roi = np.array([make_company(9, d, 0.0).truth.roi for d in range(3000)])
    assert np.median(roi, axis=0) == pytest.approx(1.5, abs=0.08)
    assert ((roi > 0.6) & (roi < 4.0)).mean() == pytest.approx(0.95, abs=0.02)
