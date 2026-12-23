"""The formulas, checked against hand calculations and against PyMC-Marketing."""

import numpy as np
import pytest

from src import config as c
from src.curves import adstock, beta_to_roi, roi_to_beta, saturation, shift_gain

REPS_TO_EMAIL = c.SHIFTS.index((0, 1))
EMAIL_TO_REPS = c.SHIFTS.index((1, 0))


def test_one_spike_fades_as_expected():
    spike = np.zeros((12, 1))
    spike[0] = 1
    carried = adstock(spike, [0.5])[:, 0]
    assert carried[:4] == pytest.approx([0.502, 0.251, 0.125, 0.063], abs=0.0005)
    assert carried.sum() == pytest.approx(1)
    assert carried[8:] == pytest.approx(0)  # nothing is left after the eight-week window


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5, 0.95])
def test_constant_spend_settles_at_one(alpha):
    assert adstock(np.ones((30, 1)), [alpha])[-1, 0] == pytest.approx(1)


def test_saturation_known_values():
    assert saturation(0, 1.5) == 0
    assert saturation(1, 1.5) == pytest.approx(0.635, abs=0.0005)


def test_worked_example_reps_to_email():
    """Reps return 1.0, email returns 2.0, both with lambda 1.5. Worked by hand."""
    lam = np.full(5, 1.5)
    beta = roi_to_beta([1.0, 2.0, 1.0, 1.0, 1.0], lam)
    gains = shift_gain(beta, lam)
    assert gains[REPS_TO_EMAIL] == pytest.approx(1.68, abs=0.005)
    assert gains[EMAIL_TO_REPS] == pytest.approx(-4.02, abs=0.005)


def test_there_and_back_never_gains():
    """Returns diminish, so a shift and its reverse cannot both pay off."""
    rng = np.random.default_rng(0)
    beta, lam = rng.uniform(0, 1, (500, 5)), rng.uniform(0.3, 4, (500, 5))
    gains = shift_gain(beta, lam)
    for position, (a, b) in enumerate(c.SHIFTS):
        back = c.SHIFTS.index((b, a))
        assert (gains[:, position] + gains[:, back] <= 1e-12).all()


def test_roi_to_beta_and_back():
    rng = np.random.default_rng(1)
    roi, lam = rng.uniform(0.2, 6, (50, 5)), rng.uniform(0.5, 3, (50, 5))
    assert beta_to_roi(roi_to_beta(roi, lam), lam) == pytest.approx(roi)


def test_formulas_match_the_library():
    """My carryover and saturation against PyMC-Marketing's own functions."""
    import pytensor.xtensor as ptx
    from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation

    rng = np.random.default_rng(2)
    spend = rng.lognormal(size=(60, 5))
    alpha, lam = rng.uniform(0.05, 0.95, 5), rng.uniform(0.5, 3, 5)

    x = ptx.as_xtensor(spend, dims=("date", "channel"))
    a = ptx.as_xtensor(alpha, dims=("channel",))
    library = geometric_adstock(x, alpha=a, l_max=c.ADSTOCK_WEEKS, normalize=True, dim="date")
    library = library.transpose("date", "channel").eval()
    assert np.allclose(adstock(spend, alpha), library, atol=1e-10, rtol=0)

    library = logistic_saturation(x, ptx.as_xtensor(lam, dims=("channel",)))
    library = library.transpose("date", "channel").eval()
    assert np.allclose(saturation(spend, lam), library, atol=1e-10, rtol=0)
