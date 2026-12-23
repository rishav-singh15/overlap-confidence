"""Every number in the project, in one place.

Run `python -m src.config` to print them all.

None of these values is an estimate from real pharma data. They are design
assumptions, chosen to be plausible.
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
SUMMARY = ROOT / "results" / "summary"
CHARTS = ROOT / "results" / "charts"
REPORT = ROOT / "report"

# ---------------------------------------------------------------- channels
# The order below is the order used in every array in the project.
CHANNELS = ["reps", "email", "webinars", "congresses", "display"]
CHANNEL_NAMES = {
    "reps": "Rep visits",
    "email": "Email",
    "webinars": "Webinars",
    "congresses": "Congresses",
    "display": "Display",
}
PLANNED_SPEND = np.array([45.0, 10.0, 12.0, 18.0, 15.0])  # £k per week
SPEND_VOLATILITY = np.array([0.25, 0.40, 0.45, 0.60, 0.40])  # sigma in the spend formula
CARRYOVER_CENTRE = np.array([0.6, 0.2, 0.4, 0.7, 0.3])  # true alpha, middle of its range
CARRYOVER_HALF_WIDTH = 0.1  # true alpha is uniform within +/- this

# ---------------------------------------------------------------- one company
N_WEEKS = 156
OVERLAPS = [0.0, 0.5, 0.8, 0.95]
OVERLAP_NAMES = {0.0: "none", 0.5: "mild", 0.8: "high", 0.95: "extreme"}
WAVE_MEMORY = 0.7  # week-to-week memory of every spend wave
BASE_SALES = 500.0  # £k per week
ROI_MEDIAN = 1.5
ROI_LOG_SD = 0.5
LAMBDA_LOW, LAMBDA_HIGH = 0.7, 2.5  # true saturation, uniform
SEASON_SIZE = 0.06  # share of base sales
SEASON_PERIOD = 52.18  # weeks
NOISE_SD = 0.06  # share of base sales
ADSTOCK_WEEKS = 8  # this week plus the seven before it

# ---------------------------------------------------------------- budget shifts
SHIFT_SIZE = 4.0  # £k per week moved from one channel to another
MIN_WORTHWHILE_GAIN = 1.0  # £k per week
SHIFTS = [(a, b) for a in range(5) for b in range(5) if a != b]  # 20 (from, to) pairs

# ---------------------------------------------------------------- hidden demand
HIDDEN_DEMAND_SHARE = 0.5  # c: how much of the shared wave is demand
HIDDEN_DEMAND_EFFECT = 0.05  # delta: lift in sales per unit of demand, share of base

# ---------------------------------------------------------------- simple regression
ASSUMED_CARRYOVER = 0.5
ASSUMED_LAMBDA = 1.5

# ---------------------------------------------------------------- Bayesian model
PRIOR_ROI_SCALE = 2.5  # HalfNormal scale of every channel's ROI, at lambda 1.5
PRIOR_LAMBDA_MEAN, PRIOR_LAMBDA_SD = 1.5, 0.75  # Gamma
PRIOR_CARRYOVER = (2.0, 2.0)  # Beta
PRIOR_INTERCEPT = (1.0, 0.3)  # Normal
PRIOR_SEASON_SD = 0.1  # Normal around zero
PRIOR_NOISE_SCALE = 0.1  # HalfNormal
HOUSE_VIEW_ROI = np.array([3.0, 0.75, 0.75, 2.5, 0.75])  # the confidently wrong prior
HOUSE_VIEW_SD_SHARE = 0.30  # sd as a share of the mean

CHAINS = 4
TUNE = 1000
DRAWS = 1000
TARGET_ACCEPT = 0.90
REFIT_DRAWS = 2000
REFIT_TARGET_ACCEPT = 0.99

# A fit passes only if all three hold.
MAX_RHAT = 1.03
MIN_ESS = 200
MAX_DIVERGENT_SHARE = 0.01  # 40 of 4,000 draws

# ---------------------------------------------------------------- decision rules
NAIVE_TAU = 0.90
TEST_FIRST_LEVEL = 1 / 3
TEST_FIRST_ALTERNATIVES = [1 / 4, 1 / 3, 1 / 2]
TAU_GRID = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
TARGET_ERROR = 0.10
UPPER_LIMIT_LEVEL = 0.95
MIN_MOVES_TO_JUDGE = 30
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 7

# ---------------------------------------------------------------- experiment batches
# Two batches with the same seed contain the same companies. The stress batches
# reuse the test companies on purpose, so that only the stress changes. They were
# planned at overlap 0.8 only. Overlap 0.5 was added after calibration and before any
# test company was made, because the tuned rule never moves at 0.8 and a rule that
# never moves cannot be stress-tested.
BATCHES = {
    "pilot": dict(seed=1100, companies=5000, overlaps=OVERLAPS),
    "control": dict(seed=2200, companies=100, overlaps=[0.8], truth="model_priors"),
    "calibration": dict(seed=3300, companies=300, overlaps=OVERLAPS),
    "test": dict(seed=4400, companies=300, overlaps=OVERLAPS),
    "hidden_demand": dict(seed=4400, companies=300, overlaps=[0.5, 0.8], hidden_demand=True),
    "wrong_prior": dict(seed=4400, companies=300, overlaps=[0.5, 0.8], prior="house_view"),
}
EXAMPLES_PER_OVERLAP = 3  # the app shows the first three test companies at each overlap

# ---------------------------------------------------------------- model names
REGRESSION = "regression"
REFERENCE = "regression_true_curves"
BAYES = "bayes"
MODELS = [REGRESSION, BAYES, REFERENCE]
MODEL_NAMES = {
    REGRESSION: "Simple regression",
    BAYES: "Bayesian model",
    REFERENCE: "Regression given the true curves (reference)",
}


def main():
    print("Channels")
    print(f"  {'':12}{'£k/week':>9}{'volatility':>12}{'carryover':>16}")
    for i, name in enumerate(CHANNELS):
        low = CARRYOVER_CENTRE[i] - CARRYOVER_HALF_WIDTH
        high = CARRYOVER_CENTRE[i] + CARRYOVER_HALF_WIDTH
        print(
            f"  {name:12}{PLANNED_SPEND[i]:>9.0f}{SPEND_VOLATILITY[i]:>12.2f}"
            f"{f'{low:.1f} to {high:.1f}':>16}"
        )
    skip = {"ROOT", "RAW", "SUMMARY", "CHARTS", "REPORT", "SHIFTS", "BATCHES"}
    skip |= {"PLANNED_SPEND", "SPEND_VOLATILITY", "CARRYOVER_CENTRE", "CHANNELS"}
    print("\nEverything else")
    for name, value in globals().items():
        if name.isupper() and name not in skip:
            print(f"  {name:26}{value}")
    print(f"  {'SHIFTS':26}{len(SHIFTS)} ordered pairs of channels")
    print("\nBatches")
    for name, batch in BATCHES.items():
        print(f"  {name:16}{batch}")


if __name__ == "__main__":
    main()
