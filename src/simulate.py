"""Makes one synthetic company whose true channel returns are known.

Run `python -m src.simulate` for a table of overlap against VIF and a picture of
one company at overlap 0 and 0.95.
"""

from dataclasses import dataclass

import numpy as np

from src import config as c
from src.curves import adstock, beta_to_roi, roi_to_beta, saturation, shift_gain

# Each ingredient has its own random stream. Adding demand, for example, cannot
# change a company's true returns, its spend noise or its sales noise.
STREAMS = {"truth": 0, "spend": 1, "demand": 2, "noise": 3}


@dataclass
class Truth:
    beta: np.ndarray  # channel strength, model units
    lam: np.ndarray  # saturation
    alpha: np.ndarray  # carryover
    intercept: float
    season: np.ndarray  # weights of the sine and the cosine
    noise_sd: float

    @property
    def roi(self):
        return beta_to_roi(self.beta, self.lam)

    @property
    def gains(self):
        """True gain of each of the 20 shifts, £k per week."""
        return shift_gain(self.beta, self.lam)


@dataclass
class Company:
    spend: np.ndarray  # weeks x channels, £k
    sales: np.ndarray  # weeks, £k
    season: np.ndarray  # weeks x 2, sine and cosine
    truth: Truth

    @property
    def spend_index(self):
        """Spend divided by plan, so 1.0 is a normal week."""
        return self.spend / c.PLANNED_SPEND

    @property
    def sales_index(self):
        """Sales divided by base sales."""
        return self.sales / c.BASE_SALES


def random_stream(seed, dataset, name):
    return np.random.default_rng([seed, dataset, STREAMS[name]])


def ar1_wave(rng, weeks, columns=None):
    """A wave with mean 0 and sd 1 that remembers 70% of last week."""
    shape = weeks if columns is None else (weeks, columns)
    wave = rng.standard_normal(shape)
    for t in range(1, weeks):
        wave[t] = c.WAVE_MEMORY * wave[t - 1] + np.sqrt(1 - c.WAVE_MEMORY**2) * wave[t]
    return wave


def season_waves(weeks):
    angle = 2 * np.pi * np.arange(weeks) / c.SEASON_PERIOD
    return np.column_stack([np.sin(angle), np.cos(angle)])


def draw_truth(rng, source="nature"):
    """Draw one company's true parameters.

    "nature" is the real experiment. It deliberately differs from the Bayesian
    model's priors. "model_priors" copies those priors exactly and is used only by
    the control batch, which tests the code.
    """
    if source == "nature":
        roi = c.ROI_MEDIAN * np.exp(c.ROI_LOG_SD * rng.standard_normal(5))
        lam = rng.uniform(c.LAMBDA_LOW, c.LAMBDA_HIGH, 5)
        alpha = c.CARRYOVER_CENTRE + rng.uniform(-1, 1, 5) * c.CARRYOVER_HALF_WIDTH
        phase = rng.uniform(0, 2 * np.pi)
        season = c.SEASON_SIZE * np.array([np.cos(phase), np.sin(phase)])
        return Truth(roi_to_beta(roi, lam), lam, alpha, 1.0, season, c.NOISE_SD)

    if source == "model_priors":
        scale = roi_to_beta(c.PRIOR_ROI_SCALE, c.ASSUMED_LAMBDA)
        beta = np.abs(rng.standard_normal(5)) * scale
        shape = (c.PRIOR_LAMBDA_MEAN / c.PRIOR_LAMBDA_SD) ** 2
        lam = rng.gamma(shape, c.PRIOR_LAMBDA_MEAN / shape, 5)
        alpha = rng.beta(*c.PRIOR_CARRYOVER, 5)
        intercept = rng.normal(*c.PRIOR_INTERCEPT)
        season = rng.normal(0, c.PRIOR_SEASON_SD, 2)
        noise_sd = np.abs(rng.normal(0, c.PRIOR_NOISE_SCALE))
        return Truth(beta, lam, alpha, intercept, season, noise_sd)

    raise ValueError(f"Unknown source of truth: {source}")


def make_spend(rng, overlap, weeks, demand=None):
    """Spend per channel, divided by plan. Overlap is the correlation between channels.

    With hidden demand, part of the shared wave is demand instead of planning. The
    shared wave keeps the same size, so the overlap between channels does not change.
    """
    planning = ar1_wave(rng, weeks)
    own = ar1_wave(rng, weeks, 5)
    shared = planning
    if demand is not None:
        share = c.HIDDEN_DEMAND_SHARE
        shared = np.sqrt(1 - share**2) * planning + share * demand
    z = np.sqrt(overlap) * shared[:, None] + np.sqrt(1 - overlap) * own
    return np.exp(c.SPEND_VOLATILITY * z - c.SPEND_VOLATILITY**2 / 2)


def make_company(seed, dataset, overlap, hidden_demand=False, truth="nature", weeks=c.N_WEEKS):
    """One company: weekly spend, weekly sales, the season, and the truth behind them."""
    facts = draw_truth(random_stream(seed, dataset, "truth"), truth)
    demand = None
    if hidden_demand:
        demand = ar1_wave(random_stream(seed, dataset, "demand"), weeks)
    x = make_spend(random_stream(seed, dataset, "spend"), overlap, weeks, demand)
    season = season_waves(weeks)

    media = saturation(adstock(x, facts.alpha), facts.lam) @ facts.beta
    noise = random_stream(seed, dataset, "noise").standard_normal(weeks)
    y = facts.intercept + season @ facts.season + media + facts.noise_sd * noise
    if hidden_demand:
        y = y + c.HIDDEN_DEMAND_EFFECT * demand
    return Company(x * c.PLANNED_SPEND, y * c.BASE_SALES, season, facts)


def company_from_batch(batch, dataset, overlap):
    """The company a batch in config.BATCHES would use for this dataset number."""
    settings = c.BATCHES[batch]
    return make_company(
        settings["seed"],
        dataset,
        overlap,
        hidden_demand=settings.get("hidden_demand", False),
        truth=settings.get("truth", "nature"),
    )


def vif(x):
    """Variance inflation factor per column: 1 means no overlap with the others.

    A channel's VIF is how many times larger the uncertainty about it becomes
    because the other channels move with it.
    """
    return np.diag(np.linalg.inv(np.corrcoef(x, rowvar=False)))


def main():
    from src.charts import company_overlap, save

    print("Average VIF of log spend over 300 companies of 156 weeks")
    print(f"  {'overlap':>8}{'theory':>9}{'measured':>10}")
    for overlap in c.OVERLAPS:
        theory = (1 + 3 * overlap) / ((1 - overlap) * (1 + 4 * overlap))
        seen = [
            vif(np.log(make_company(1, d, overlap).spend)).mean() for d in range(300)
        ]
        print(f"  {overlap:>8}{theory:>9.1f}{np.mean(seen):>10.1f}")
    print("Saved", save(company_overlap(), "company_overlap").relative_to(c.ROOT))


if __name__ == "__main__":
    main()
