"""Turns the raw results and the frozen thresholds into the small tables that everything
public reads: the charts, the notebooks, the app and the one-page PDF.

Run `python -m src.summarise`. It takes under a minute and never fits a model.
"""

import pandas as pd

from src import config as c
from src.decide import headline, verdicts
from src.metrics import (
    always_act,
    calibration_table,
    perfect_knowledge,
    roi_coverage,
    score_choice,
    to_grid,
    trade_off_curve,
)
from src.run_batch import read_raw
from src.tune import load_thresholds

SCORED = ["test", "hidden_demand", "wrong_prior"]  # the batches with fresh companies
NAIVE, TUNED, ALWAYS, PERFECT = "naive_90", "tuned", "always_act", "perfect_knowledge"


def _groups(batches, table="scores"):
    """Yield (batch, model, overlap, rows) in a fixed order."""
    for batch in batches:
        rows = read_raw(batch, table)
        for model in c.MODELS:
            for overlap in c.BATCHES[batch]["overlaps"]:
                yield batch, model, overlap, rows[
                    (rows.model == model) & (rows.overlap == overlap)
                ]


def _healthy(batch, overlap, rows):
    """Only the companies whose Bayesian fit passed every health check."""
    health = read_raw(batch, "health")
    passed = health[(health.overlap == overlap) & health.passed].dataset
    return rows[rows.dataset.isin(passed)]


def headline_table(thresholds):
    """Every main metric, for every model, overlap, batch and rule."""
    out = []
    for batch, model, overlap, rows in _groups(SCORED):
        for fits in ("all", "healthy"):
            grid = to_grid(rows if fits == "all" else _healthy(batch, overlap, rows))
            taus = {NAIVE: c.NAIVE_TAU, TUNED: thresholds[model, overlap]}
            choices = {
                rule: headline(grid["p_gain"], grid["mean_gain"], tau)
                for rule, tau in taus.items()
            }
            choices[ALWAYS] = always_act(grid)
            choices[PERFECT] = perfect_knowledge(grid)
            for rule, choice in choices.items():
                label = dict(batch=batch, model=model, overlap=overlap, rule=rule, fits=fits)
                label["tau"] = taus.get(rule)
                out.append({**label, **score_choice(grid, choice)})
    return pd.DataFrame(out)


def tradeoff_table():
    out = []
    for batch, model, overlap, rows in _groups(SCORED):
        curve = trade_off_curve(to_grid(rows))
        out.append(_label(curve, batch=batch, model=model, overlap=overlap))
    return pd.concat(out)


def calibration_summary():
    out = []
    for batch, model, overlap, rows in _groups(["control", *SCORED]):
        table = calibration_table(rows.p_gain, rows.true_gain)
        out.append(_label(table, batch=batch, model=model, overlap=overlap))
    return pd.concat(out)


def coverage_table():
    out = []
    for batch, model, overlap, rows in _groups(SCORED, "roi"):
        for channel in c.CHANNELS:
            result = roi_coverage(rows[rows.channel == channel])
            label = dict(batch=batch, model=model, overlap=overlap, channel=channel)
            out.append({**label, **result})
        out.append({**label, "channel": "all", **roi_coverage(rows)})
    return pd.DataFrame(out)


def verdict_table(thresholds):
    """Share of shifts per verdict, and share of companies per kind of answer."""
    out = []
    for batch, model, overlap, rows in _groups(SCORED):
        grid = to_grid(rows)
        for rule, tau in {NAIVE: c.NAIVE_TAU, TUNED: thresholds[model, overlap]}.items():
            for level in c.TEST_FIRST_ALTERNATIVES:
                verdict = verdicts(
                    grid["p_gain"], grid["mean_gain"], grid["p_worth"], tau, level
                )
                move, test = verdict == "Move", verdict == "Test first"
                recommends = move.any(axis=1)
                unsure = ~recommends & test.any(axis=1)
                out.append(
                    {
                        "batch": batch,
                        "model": model,
                        "overlap": overlap,
                        "rule": rule,
                        "test_first_level": level,
                        "move": move.mean(),
                        "test_first": test.mean(),
                        "hold": (verdict == "Hold").mean(),
                        "companies_recommend": recommends.mean(),
                        "companies_dont_know": unsure.mean(),
                        "companies_stay_put": (~recommends & ~unsure).mean(),
                    }
                )
    return pd.DataFrame(out)


def example_table(thresholds):
    """The first three test companies at each overlap level. Chosen by rule, not by eye."""
    out = []
    for _, model, overlap, rows in _groups(["test"]):
        rows = rows[rows.dataset < c.EXAMPLES_PER_OVERLAP].copy()
        scored = rows.p_gain, rows.mean_gain, rows.p_worth
        rows["verdict_naive"] = verdicts(*scored, c.NAIVE_TAU)
        rows["verdict_tuned"] = verdicts(*scored, thresholds[model, overlap])
        out.append(rows)
    return pd.concat(out)


def prediction_table(headline_rows):
    """Marks predictions.md against the results, using only the rules written there."""
    rows = headline_rows[headline_rows.fits == "all"].set_index(["batch", "model", "overlap", "rule"])

    def find(batch, model, overlap, rule):
        return rows.loc[(batch, model, overlap, rule)]

    def verdict(checks):
        """checks holds True, False, or None where there were fewer than 30 moves."""
        if False in checks:
            return "wrong"
        return "too few to judge" if None in checks or not checks else "right"

    def show(row):
        if row.note:
            return f"{row.moves} moves"
        return f"{row.actual_error:.1%} wrong ({row.actual_low:.1%} to {row.actual_high:.1%})"

    out = []

    gaps = [find("test", c.REGRESSION, overlap, NAIVE).gap for overlap in c.OVERLAPS]
    out.append((
        "The regression's gap grows with overlap",
        verdict([bool(b > a) for a, b in zip(gaps, gaps[1:])]),
        "gap of " + ", ".join(f"{100 * gap:.1f}" for gap in gaps) + " points",
    ))

    simple, bayes = (find("test", model, 0.8, NAIVE) for model in (c.REGRESSION, c.BAYES))
    judged = not (simple.note or bayes.note)
    out.append((
        "The Bayesian model has a smaller gap, but acts less",
        verdict([bool(bayes.gap < simple.gap and bayes.action_rate < simple.action_rate)
                 if judged else None]),
        f"gap {100 * bayes.gap:.1f} against {100 * simple.gap:.1f} points, "
        f"acts in {bayes.action_rate:.0%} against {simple.action_rate:.0%}",
    ))

    tuned = [(m, o, find("test", m, o, TUNED)) for m in c.MODELS for o in c.OVERLAPS]
    enough = [(m, o, row) for m, o, row in tuned if not row.note]
    out.append((
        "Tuned thresholds keep the actual error near 10% on fresh companies",
        verdict([bool(row.actual_low <= c.TARGET_ERROR) for _, _, row in enough]),
        "; ".join(f"{m} at {o:g}: {show(row)}" for m, o, row in enough),
    ))

    def stressed(batch, model):
        """Is the tuned rule broken, at every overlap where it moved often enough?"""
        found = [(o, find(batch, model, o, TUNED)) for o in c.BATCHES[batch]["overlaps"]]
        enough = [(o, row) for o, row in found if not row.note]
        checks = [bool(row.actual_low > c.TARGET_ERROR) for _, row in enough] or [None]
        words = [f"{model} at {o:g}: {show(row)}" for o, row in enough or found]
        return checks, "; ".join(words)

    simple_checks, simple_words = stressed("hidden_demand", c.REGRESSION)
    bayes_checks, bayes_words = stressed("hidden_demand", c.BAYES)
    out.append((
        "Hidden demand breaks both models, even with tuned thresholds",
        verdict(simple_checks + bayes_checks),
        f"{simple_words}; {bayes_words}",
    ))

    prior_checks, prior_words = stressed("wrong_prior", c.BAYES)
    out.append((
        "A confident wrong prior breaks the Bayesian model",
        verdict(prior_checks),
        prior_words,
    ))

    table = pd.DataFrame(out, columns=["prediction", "result", "evidence"])
    table.insert(0, "number", range(1, len(table) + 1))
    return table


def _label(table, **labels):
    for position, (name, value) in enumerate(labels.items()):
        table.insert(position, name, value)
    return table


def summarise_all(folder=c.SUMMARY):
    thresholds = load_thresholds()
    main_table = headline_table(thresholds)
    tables = {
        "headline": main_table,
        "tradeoff": tradeoff_table(),
        "calibration": calibration_summary(),
        "roi_coverage": coverage_table(),
        "verdict_mix": verdict_table(thresholds),
        "examples": example_table(thresholds),
        "predictions": prediction_table(main_table),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = folder / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return tables


def main():
    tables = summarise_all()
    for name, table in tables.items():
        print(f"Saved {name}.csv ({len(table)} rows)")
    main_rows = tables["headline"].query("fits == 'all' and rule in ['naive_90', 'tuned']")
    print("\nError of the headline shift, claimed against actual\n")
    print(
        f"{'batch':15}{'model':24}{'overlap':>8} {'rule':10}{'acts':>6}{'moves':>7}"
        f"{'claimed':>9}{'actual':>8}{'95% interval':>17}{'gain':>7}"
    )
    for row in main_rows.itertuples():
        claimed, actual, span = "", "", row.note if row.moves else "never moves"
        if not row.note:
            claimed, actual = f"{row.claimed_error:.1%}", f"{row.actual_error:.1%}"
            span = f"{row.actual_low:.1%} to {row.actual_high:.1%}"
        print(
            f"{row.batch:15}{row.model:24}{row.overlap:>8} {row.rule:10}{row.action_rate:>6.0%}"
            f"{row.moves:>7}{claimed:>9}{actual:>8}{span:>17}{row.gain_captured:>7.0%}"
        )

    print("\nPredictions")
    for row in tables["predictions"].itertuples():
        print(f"  {row.number}. {row.prediction}: {row.result.upper()}\n     {row.evidence}")


if __name__ == "__main__":
    main()
