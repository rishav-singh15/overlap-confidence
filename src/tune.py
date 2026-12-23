"""Sets the confidence threshold for each model at each overlap level.

Run `python -m src.tune` after the calibration batch and before the test batch.
Only calibration companies are used. The result is frozen in thresholds.csv.
"""

import numpy as np
import pandas as pd

from src import config as c
from src.decide import tune_threshold
from src.metrics import to_grid
from src.run_batch import log, read_raw

PATH = c.SUMMARY / "thresholds.csv"


def tune_all():
    scores = read_raw("calibration", "scores")
    rows = []
    for model in c.MODELS:
        for overlap in c.OVERLAPS:
            grid = to_grid(scores[(scores.model == model) & (scores.overlap == overlap)])
            tuned = tune_threshold(grid["p_gain"], grid["mean_gain"], grid["true_gain"])
            companies = len(grid["p_gain"])
            rows.append({"model": model, "overlap": overlap, "companies": companies, **tuned})
    return pd.DataFrame(rows)


def load_thresholds():
    """{(model, overlap): tau}. An infinite tau means "never Move at this overlap"."""
    table = pd.read_csv(PATH)
    return {(row.model, row.overlap): row.tau for row in table.itertuples()}


def describe(tau):
    return "never Move" if np.isinf(tau) else f"{tau:.1%}"


def main():
    table = tune_all()
    c.SUMMARY.mkdir(parents=True, exist_ok=True)
    table.to_csv(PATH, index=False, float_format="%.6g", lineterminator="\n")
    log("thresholds tuned and frozen")
    print(f"To be wrong at most {c.TARGET_ERROR:.0%} of the time, demand this much confidence\n")
    print(f"{'model':24}{'overlap':>8}{'threshold':>12}{'moves':>7}{'wrong':>7}{'limit':>8}")
    for row in table.itertuples():
        limit = "" if np.isnan(row.upper_limit) else f"{row.upper_limit:.1%}"
        print(
            f"{row.model:24}{row.overlap:>8}{describe(row.tau):>12}"
            f"{row.moves:>7}{row.wrong:>7}{limit:>8}"
        )


if __name__ == "__main__":
    main()
