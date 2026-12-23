"""Model 2: the Bayesian marketing mix model, built with PyMC-Marketing.

Unlike the regression it is not told the response curves. It learns carryover,
saturation and strength for each channel, starting from the priors in config.py.

Compiling the model takes far longer than handing it new data, so `compile_model`
runs once and `fit_fast` swaps in one company after another.

Run `python -m src.bayes` to fit one easy company, with no overlap, and draw three
pictures that check the model.
"""

import time
import warnings
from dataclasses import dataclass

import arviz as az
import numpy as np
import nutpie
import pandas as pd
import xarray as xr
from pymc_extras.prior import Prior
from pymc_marketing.mmm import (
    MMM,
    FixedScaling,
    GeometricAdstock,
    LogisticSaturation,
    Scaling,
)

from src import config as c
from src.curves import beta_to_roi, roi_to_beta, shift_gain
from src.simulate import make_company

SEASON = ["season_sin", "season_cos"]
KEEP = ["saturation_beta", "saturation_lam", "adstock_alpha"]


@dataclass
class Draws:
    """Posterior draws of one fit. Each array is chains x draws x channels."""

    beta: np.ndarray
    lam: np.ndarray
    alpha: np.ndarray
    divergences: int
    seconds: float


# ---------------------------------------------------------------- the model
def strength_prior(name):
    """The prior on channel strength, written as a belief about ROI at lambda 1.5."""
    if name == "base":
        scale = roi_to_beta(c.PRIOR_ROI_SCALE, c.ASSUMED_LAMBDA)
        return Prior("HalfNormal", sigma=_by_channel(scale), dims="channel")
    if name == "house_view":
        mean = roi_to_beta(c.HOUSE_VIEW_ROI, c.ASSUMED_LAMBDA)
        sd = c.HOUSE_VIEW_SD_SHARE * mean
        return Prior("Gamma", mu=_by_channel(mean), sigma=_by_channel(sd), dims="channel")
    raise ValueError(f"Unknown prior: {name}")


def _by_channel(values):
    return xr.DataArray(values, dims="channel")


def as_tables(company):
    """The company's data in the layout PyMC-Marketing expects, in raw £k."""
    x = pd.DataFrame(company.spend, columns=c.CHANNELS)
    x.insert(0, "week", pd.date_range("2023-01-02", periods=len(x), freq="W-MON"))
    x[SEASON] = company.season
    return x, pd.Series(company.sales, name="sales")


def build_model(company, prior="base"):
    """The PyMC-Marketing model with this company's data in it.

    Spend and sales are scaled by fixed constants, so the parameters come out in the
    same units as the truth and can be compared with it directly.
    """
    config = {
        "intercept": Prior("Normal", mu=c.PRIOR_INTERCEPT[0], sigma=c.PRIOR_INTERCEPT[1]),
        "gamma_control": Prior("Normal", mu=0, sigma=c.PRIOR_SEASON_SD, dims="control"),
        "likelihood": Prior(
            "Normal", sigma=Prior("HalfNormal", sigma=c.PRIOR_NOISE_SCALE), dims="date"
        ),
        "adstock_alpha": Prior(
            "Beta", alpha=c.PRIOR_CARRYOVER[0], beta=c.PRIOR_CARRYOVER[1], dims="channel"
        ),
        "saturation_lam": Prior(
            "Gamma", mu=c.PRIOR_LAMBDA_MEAN, sigma=c.PRIOR_LAMBDA_SD, dims="channel"
        ),
        "saturation_beta": strength_prior(prior),
    }
    plan = dict(zip(c.CHANNELS, c.PLANNED_SPEND.tolist()))
    mmm = MMM(
        date_column="week",
        channel_columns=c.CHANNELS,
        control_columns=SEASON,
        target_column="sales",
        adstock=GeometricAdstock(l_max=c.ADSTOCK_WEEKS, normalize=True),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            target=FixedScaling(dims=(), value=c.BASE_SALES),
            channel=FixedScaling(dims=(), value=plan),
        ),
        model_config=config,
    )
    mmm.build_model(*as_tables(company))
    return mmm


# ---------------------------------------------------------------- fitting
def compile_model(prior="base", weeks=c.N_WEEKS):
    """Compile once. The company used here is a placeholder: its data gets replaced."""
    mmm = build_model(make_company(0, 0, 0.0, weeks=weeks), prior)
    return nutpie.compile_pymc_model(mmm.model, var_names=KEEP)


def fit_fast(compiled, company, seed, draws=c.DRAWS, tune=c.TUNE, target=c.TARGET_ACCEPT):
    """Swap one company into the compiled model and sample its posterior with NUTS."""
    start = time.perf_counter()
    trace = nutpie.sample(
        compiled.with_data(channel_data=company.spend, target_data=company.sales),
        chains=c.CHAINS,
        cores=1,
        tune=tune,
        draws=draws,
        target_accept=target,
        seed=seed,
        save_warmup=False,
        progress_bar=False,
    )
    return _collect(trace, time.perf_counter() - start)


def fit_library(company, prior="base", seed=0, draws=c.DRAWS, tune=c.TUNE):
    """The same fit through the library's own mmm.fit. Slower. Returns the model too."""
    mmm = build_model(company, prior)
    start = time.perf_counter()
    trace = mmm.fit(
        *as_tables(company),
        chains=c.CHAINS,
        tune=tune,
        draws=draws,
        target_accept=c.TARGET_ACCEPT,
        random_seed=seed,
        progressbar=False,
    )
    return _collect(trace, time.perf_counter() - start), mmm


def _collect(trace, seconds):
    posterior = trace.posterior.to_dataset()
    beta, lam, alpha = (
        posterior[name].transpose("chain", "draw", "channel").to_numpy() for name in KEEP
    )
    divergences = int(trace.sample_stats["diverging"].sum())
    return Draws(beta, lam, alpha, divergences, seconds)


# ---------------------------------------------------------------- health checks
def health(draws):
    """Can the sampler's output be trusted? Looks at every beta and lambda."""
    dims = ("chain", "draw", "channel")
    checked = xr.Dataset({"beta": (dims, draws.beta), "lam": (dims, draws.lam)})
    rhat, ess = az.rhat(checked), az.ess(checked)
    result = {
        "rhat_max": float(max(rhat[name].max() for name in checked)),
        "ess_min": float(min(ess[name].min() for name in checked)),
        "divergences": draws.divergences,
    }
    allowed = c.MAX_DIVERGENT_SHARE * draws.beta.shape[0] * draws.beta.shape[1]
    result["passed"] = bool(
        result["rhat_max"] <= c.MAX_RHAT
        and result["ess_min"] >= c.MIN_ESS
        and result["divergences"] <= allowed
    )
    return result


def fit_with_checks(compiled, company, seed):
    """Fit once. If a check fails, refit once with more care. Never drop a fit."""
    draws = fit_fast(compiled, company, seed)
    result = {**health(draws), "refitted": False}
    if not result["passed"]:
        first_try = draws.seconds
        draws = fit_fast(
            compiled, company, seed + 1, draws=c.REFIT_DRAWS, target=c.REFIT_TARGET_ACCEPT
        )
        draws.seconds += first_try
        result = {**health(draws), "refitted": True}
    return draws, {"seconds": draws.seconds, **result}


# ---------------------------------------------------------------- answers
def score_shifts(draws):
    """Turn draws of the curves into draws of the gain, then count how many are good."""
    gains = shift_gain(draws.beta, draws.lam).reshape(-1, len(c.SHIFTS))
    return {
        "p_gain": (gains > 0).mean(axis=0),
        "mean_gain": gains.mean(axis=0),
        "p_worth": (gains >= c.MIN_WORTHWHILE_GAIN).mean(axis=0),
    }


def roi_intervals(draws, level=0.90):
    """Estimated ROI per channel with its 90% interval."""
    roi = beta_to_roi(draws.beta, draws.lam).reshape(-1, len(c.CHANNELS))
    tail = (1 - level) / 2
    low, high = np.quantile(roi, [tail, 1 - tail], axis=0)
    return {"roi_mean": roi.mean(axis=0), "roi_low": low, "roi_high": high}


def predictive_draws(mmm, company, seed=1):
    """Weekly sales (£k) the model expects, from its priors alone and after fitting."""
    x, y = as_tables(company)
    before = mmm.sample_prior_predictive(x, y, samples=1000, random_seed=seed)
    after = mmm.sample_posterior_predictive(x, random_seed=seed, progressbar=False)
    return tuple(
        found["y"].transpose("date", ...).to_numpy().reshape(len(y), -1) * c.BASE_SALES
        for found in (before, after)
    )


def main():
    from src import charts

    warnings.filterwarnings("ignore")
    company = make_company(1, 0, 0.0)
    draws, mmm = fit_library(company)
    print("One company at overlap 0, fitted through the library")
    print(f"  {'seconds':12}{draws.seconds:.0f}")
    for name, value in health(draws).items():
        print(f"  {name:12}{value if isinstance(value, (bool, int)) else round(value, 3)}")

    before, after = predictive_draws(mmm, company)
    pictures = {
        "easy_company_before_fitting": charts.predictive_check(
            company.sales, before, "What the priors alone expect", "Before seeing any sales."
        ),
        "easy_company_after_fitting": charts.predictive_check(
            company.sales, after, "What the fitted model expects", "After seeing the sales."
        ),
        "easy_company_roi": charts.roi_estimates(
            company, {c.BAYES: roi_intervals(draws)}
        ),
    }
    for name, figure in pictures.items():
        print("Saved", charts.save(figure, name).relative_to(c.ROOT))


if __name__ == "__main__":
    main()
