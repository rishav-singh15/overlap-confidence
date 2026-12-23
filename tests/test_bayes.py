"""The Bayesian model. The quick tests need no fitting. The slow ones fit real models."""

from dataclasses import replace

import numpy as np
import pytest

from src import bayes
from src import config as c
from src.curves import adstock, roi_to_beta, saturation
from src.simulate import make_company


def fake_draws(beta, lam, divergences=0, noise=0.0):
    """Well-behaved draws around one set of values, without fitting anything."""
    rng = np.random.default_rng(0)
    shape = (4, 1000, 5)
    return bayes.Draws(
        beta=beta + noise * rng.standard_normal(shape),
        lam=np.broadcast_to(lam, shape) + 1e-6 * rng.standard_normal(shape),
        alpha=np.full(shape, 0.5),
        divergences=divergences,
        seconds=0.0,
    )


def test_every_channel_starts_with_the_same_roi_belief():
    sigma = bayes.strength_prior("base").parameters["sigma"].to_numpy()
    assert sigma == pytest.approx([0.354, 0.079, 0.094, 0.142, 0.118], abs=0.0005)


def test_certain_draws_give_certain_answers():
    """Email returns 3, reps return 1, and every draw agrees."""
    lam = np.full(5, 1.5)
    scores = bayes.score_shifts(fake_draws(roi_to_beta([1, 3, 1, 1, 1], lam), lam))
    reps_to_email = c.SHIFTS.index((0, 1))
    email_to_reps = c.SHIFTS.index((1, 0))
    assert scores["p_gain"][reps_to_email] == scores["p_worth"][reps_to_email] == 1
    assert scores["p_gain"][email_to_reps] == scores["p_worth"][email_to_reps] == 0


def test_health_check_catches_bad_fits():
    lam, beta = np.full(5, 1.5), np.full(5, 0.2)
    good = fake_draws(beta, lam, noise=0.01)
    assert bayes.health(good)["passed"]
    assert not bayes.health(replace(good, divergences=41))["passed"]
    stuck = good.beta.copy()
    stuck[0] += 0.05  # one chain settled somewhere else
    assert not bayes.health(replace(good, beta=stuck))["passed"]


@pytest.mark.slow
def test_fast_route_matches_the_library():
    """Compile once and swap data, against the library's own mmm.fit, on long runs."""
    company = make_company(1, 3, 0.8)
    fast = bayes.fit_fast(bayes.compile_model(), company, seed=1, draws=8000)
    library, mmm = bayes.fit_library(company, seed=2, draws=8000)
    ours, theirs = bayes.score_shifts(fast), bayes.score_shifts(library)
    assert np.abs(ours["p_gain"] - theirs["p_gain"]).max() < 0.02
    assert np.abs(ours["p_worth"] - theirs["p_worth"]).max() < 0.02

    # My saturation curve against the library's, for the same posterior draws.
    curve = mmm.sample_saturation_curve(
        max_value=2.0, num_points=9, num_samples=None, original_scale=False
    ).transpose("chain", "draw", "channel", "x")
    x = curve["x"].to_numpy()
    mine = library.beta[..., None] * saturation(x, library.lam[..., None])
    assert np.allclose(mine, curve.to_numpy(), atol=1e-6)


@pytest.mark.slow
def test_easy_company_is_recovered():
    """No overlap, a sixth of the usual noise and 600 weeks: the truth should be found."""
    company = make_company(1, 4, 0.0, weeks=600)
    t = company.truth
    media = saturation(adstock(company.spend_index, t.alpha), t.lam) @ t.beta
    clean = c.BASE_SALES * (t.intercept + company.season @ t.season + media)
    company = replace(company, sales=clean + (company.sales - clean) / 6)
    draws = bayes.fit_fast(bayes.compile_model(weeks=600), company, seed=1)
    roi = bayes.roi_intervals(draws)
    inside = (roi["roi_low"] <= t.roi) & (t.roi <= roi["roi_high"])
    assert inside.sum() >= 4
