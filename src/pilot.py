"""The regression-only pilot: 5,000 companies at each overlap level, in about a minute.

Run `python -m src.pilot`. It answers two questions before any slow work starts:
is a "90% confident" shift wrong more often than claimed, and does that need someone
to pick the best of 20 shifts, or does it also happen to a shift fixed in advance?
"""

import numpy as np
import pandas as pd

from src import config as c
from src.decide import NO_MOVE, headline
from src.metrics import error_rates, score_choice
from src.regression import fit_reference, fit_regression, roi_intervals, score_shifts
from src.simulate import company_from_batch

GATE_OVERLAP, GATE_GAP = 0.8, 0.05
FITTERS = {c.REGRESSION: fit_regression, c.REFERENCE: fit_reference}


def fixed_in_advance(grid):
    """One shift per company, chosen by its number and not by looking at the data."""
    companies = np.arange(len(grid["p_gain"]))
    shift = companies % len(c.SHIFTS)
    confident = grid["p_gain"][companies, shift] >= c.NAIVE_TAU
    worthwhile = grid["mean_gain"][companies, shift] >= c.MIN_WORTHWHILE_GAIN
    return np.where(confident & worthwhile, shift, NO_MOVE)


def score_level(overlap, companies):
    """Fit both regressions to every company at one overlap level."""
    names = ["p_gain", "mean_gain", "p_worth", "true_gain", "covered"]
    kept = {model: {name: [] for name in names} for model in FITTERS}
    for dataset in range(companies):
        company = company_from_batch("pilot", dataset, overlap)
        for model, fitter in FITTERS.items():
            fit = fitter(company)
            for name, values in score_shifts(fit).items():
                kept[model][name].append(values)
            kept[model]["true_gain"].append(company.truth.gains)
            roi, truth = roi_intervals(fit), company.truth.roi
            covered = (roi["roi_low"] <= truth) & (truth <= roi["roi_high"])
            kept[model]["covered"].append(covered)
    return {
        model: {name: np.array(rows) for name, rows in grid.items()}
        for model, grid in kept.items()
    }


def run_pilot():
    rows = []
    for overlap in c.OVERLAPS:
        grids = score_level(overlap, c.BATCHES["pilot"]["companies"])
        for model, grid in grids.items():
            best = headline(grid["p_gain"], grid["mean_gain"], c.NAIVE_TAU)
            fixed = error_rates(grid, fixed_in_advance(grid))
            rows.append(
                {
                    "model": model,
                    "overlap": overlap,
                    **score_choice(grid, best),
                    "fixed_moves": fixed["moves"],
                    "fixed_claimed_error": fixed["claimed_error"],
                    "fixed_actual_error": fixed["actual_error"],
                    "fixed_actual_low": fixed["actual_low"],
                    "fixed_actual_high": fixed["actual_high"],
                    "roi_interval_coverage": grid["covered"].mean(),
                }
            )
    table = pd.DataFrame(rows).sort_values(["model", "overlap"], ascending=[False, True])
    c.SUMMARY.mkdir(parents=True, exist_ok=True)
    table.to_csv(c.SUMMARY / "pilot.csv", index=False, float_format="%.6g", lineterminator="\n")
    return table


def main():
    table = run_pilot()
    print("Error of the headline shift at 90% confidence\n")
    print(
        f"{'model':24}{'overlap':>8}{'acts':>7}{'claimed':>9}{'actual':>8}"
        f"{'95% interval':>17}{'fixed shift':>13}{'gain':>7}{'ROI cover':>11}"
    )
    for row in table.itertuples():
        print(
            f"{row.model:24}{row.overlap:>8}{row.action_rate:>7.0%}{row.claimed_error:>9.1%}"
            f"{row.actual_error:>8.1%}{f'{row.actual_low:.1%} to {row.actual_high:.1%}':>17}"
            f"{row.fixed_actual_error:>13.1%}{row.gain_captured:>7.0%}"
            f"{row.roi_interval_coverage:>11.1%}"
        )
    gate = table[(table.model == c.REFERENCE) & (table.overlap == GATE_OVERLAP)].iloc[0]
    passed = gate.gap >= GATE_GAP and gate.gap_low > 0
    print(
        f"\nGate 1 (does the effect hold with the true curves at overlap {GATE_OVERLAP}?): "
        f"{'YES' if passed else 'NO'}. Gap {100 * gate.gap:.1f} points, "
        f"interval {100 * gate.gap_low:.1f} to {100 * gate.gap_high:.1f}."
    )


if __name__ == "__main__":
    main()
