"""Runs all three models on one batch of companies, in parallel. Slow, and safe to stop.

    python -m src.run_batch --timing                      how long would it take here?
    python -m src.run_batch --batch control --workers 4   run a batch, or carry on with it
    python -m src.run_batch --check 5                     re-fit 5 saved companies and compare

Results are saved after every fit. Stop with Ctrl+C at any time and run the same
command again: finished companies are skipped.
"""

import argparse
import hashlib
import multiprocessing
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import bayes, regression
from src import config as c
from src.metrics import calibration_table
from src.simulate import company_from_batch, vif

FLOAT = "%.6g"
RUN_LOG = c.ROOT / "results" / "run_log.csv"
TABLES = ["scores", "roi", "health"]  # health is written last: a row there means "done"
FROM_TO = pd.DataFrame(
    [(c.CHANNELS[a], c.CHANNELS[b]) for a, b in c.SHIFTS], columns=["from", "to"]
)
HEALTH_COLUMNS = ["overlap", "dataset", "seconds", "rhat_max", "ess_min", "divergences"]
HEALTH_COLUMNS += ["refitted", "passed", "vif"]
_compiled = None  # each worker process compiles the model once and keeps it here


# ---------------------------------------------------------------- one company
def start_worker(prior):
    global _compiled
    _compiled = bayes.compile_model(prior)


def run_one(task):
    """Fit all three models to one company and return its rows for the three tables."""
    batch, overlap, dataset = task
    company = company_from_batch(batch, dataset, overlap)
    key = [c.BATCHES[batch]["seed"], dataset, c.OVERLAPS.index(overlap), 9]
    sampler_seed = int(np.random.SeedSequence(key).generate_state(1)[0])
    draws, health = bayes.fit_with_checks(_compiled, company, sampler_seed)
    answers = {
        c.REGRESSION: (regression, regression.fit_regression(company)),
        c.BAYES: (bayes, draws),
        c.REFERENCE: (regression, regression.fit_reference(company)),
    }

    scores, roi = [], []
    for model, (module, fit) in answers.items():
        label = {"overlap": overlap, "dataset": dataset, "model": model}
        shifts = FROM_TO.assign(**module.score_shifts(fit), true_gain=company.truth.gains)
        channels = pd.DataFrame({"channel": c.CHANNELS, **module.roi_intervals(fit)})
        scores.append(shifts.assign(**label))
        roi.append(channels.assign(true_roi=company.truth.roi, **label))
    health.update(overlap=overlap, dataset=dataset, vif=vif(np.log(company.spend)).mean())
    return {
        "scores": _label_first(pd.concat(scores)),
        "roi": _label_first(pd.concat(roi)),
        "health": pd.DataFrame([health])[HEALTH_COLUMNS],
    }


def _label_first(rows):
    label = ["overlap", "dataset", "model"]
    return rows[label + [name for name in rows.columns if name not in label]]


# ---------------------------------------------------------------- saved files
def raw_path(batch, table):
    return c.RAW / f"{batch}_{table}.csv"


def read_raw(batch, table):
    return pd.read_csv(raw_path(batch, table))


def already_done(batch):
    """The (overlap, company) pairs already saved. Half-written companies are cleared."""
    if not raw_path(batch, "health").exists():
        for table in TABLES:
            raw_path(batch, table).unlink(missing_ok=True)
        return set()
    done = set(read_raw(batch, "health")[["overlap", "dataset"]].itertuples(index=False, name=None))
    for table in ("scores", "roi"):
        rows = read_raw(batch, table)
        pairs = pd.MultiIndex.from_frame(rows[["overlap", "dataset"]])
        complete = pairs.isin(list(done))
        if not complete.all():
            _write(rows[complete], raw_path(batch, table))
    return done


def _write(rows, path, mode="w"):
    header = mode == "w" or not path.exists()
    rows.to_csv(
        path, mode=mode, header=header, index=False, float_format=FLOAT, lineterminator="\n"
    )


def _sort_files(batch):
    """Workers finish in any order. Sorting makes the files the same every time."""
    for table in TABLES:
        rows = read_raw(batch, table)
        keys = ["overlap", "dataset"]
        if "model" in rows:
            rows["order"] = rows["model"].map(c.MODELS.index)
            keys.append("order")
        rows = rows.sort_values(keys, kind="stable").drop(columns="order", errors="ignore")
        _write(rows, raw_path(batch, table))


def fingerprint(path):
    """A short code that changes if the file's text changes in any way."""
    if not path.exists():
        return "missing"
    text = path.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def log(event):
    """Note what ran and when, next to fingerprints of the two files that must come first."""
    row = {
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "predictions": fingerprint(c.ROOT / "predictions.md"),
        "thresholds": fingerprint(c.SUMMARY / "thresholds.csv"),
    }
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    _write(pd.DataFrame([row]), RUN_LOG, mode="a")


# ---------------------------------------------------------------- one batch
def run_batch(batch, workers, limit=None):
    """Run every company in the batch that is not saved yet."""
    settings = c.BATCHES[batch]
    c.RAW.mkdir(parents=True, exist_ok=True)
    companies = min(limit or settings["companies"], settings["companies"])
    tasks = [(batch, o, d) for d in range(companies) for o in settings["overlaps"]]
    done = already_done(batch)
    todo = [task for task in tasks if task[1:] not in done]
    print(f"Batch {batch}: {len(tasks)} fits, {len(tasks) - len(todo)} already done")
    if not todo:
        return
    log(f"{batch} batch started" if not done else f"{batch} batch continued")
    start = time.time()
    context = multiprocessing.get_context("spawn")
    prior = settings.get("prior", "base")
    with context.Pool(workers, initializer=start_worker, initargs=(prior,)) as pool:
        try:
            for count, result in enumerate(pool.imap_unordered(run_one, todo), start=1):
                for table in TABLES:
                    _write(result[table], raw_path(batch, table), mode="a")
                minutes_left = (time.time() - start) / count * (len(todo) - count) / 60
                h = result["health"].iloc[0]
                print(
                    f"[{count}/{len(todo)}] overlap {h.overlap} company {h.dataset}: "
                    f"{h.seconds:.0f}s, R-hat {h.rhat_max:.3f}, ESS {h.ess_min:.0f}, "
                    f"divergences {h.divergences}{', refitted' if h.refitted else ''}"
                    f"{'' if h.passed else ', FAILED'}  ({minutes_left:.0f} min left)",
                    flush=True,
                )
        except KeyboardInterrupt:
            pool.terminate()
            print("\nStopped. Run the same command again to carry on.")
            return
    _sort_files(batch)
    log(f"{batch} batch finished")


def health_summary(batch):
    health = read_raw(batch, "health")
    print(f"\nHealth of the {batch} batch")
    table = health.groupby("overlap").agg(
        fits=("passed", "size"),
        refitted=("refitted", "sum"),
        failed=("passed", lambda passed: int((~passed).sum())),
        median_seconds=("seconds", "median"),
        average_vif=("vif", "mean"),
    )
    print(table.round(1).to_string())


def control_check():
    """Gate 2. Truth came from the model's own priors, so claims and reality must agree."""
    scores = read_raw("control", "scores")
    scores = scores[scores.model == c.BAYES]
    print("\nControl batch: claimed chance of a gain against how often it came true")
    table = calibration_table(scores.p_gain, scores.true_gain)
    print(table.round(3).to_string(index=False))


# ---------------------------------------------------------------- timing and checking
def time_fits(fits=4):
    """Time a few real fits on this computer and project the full experiment."""
    start = time.perf_counter()
    start_worker("base")
    print(f"Compiling the model once: {time.perf_counter() - start:.0f} s")
    seconds = []
    for dataset in range(fits):
        overlap = c.OVERLAPS[dataset % len(c.OVERLAPS)]
        health = run_one(("control", overlap, dataset))["health"].iloc[0]
        seconds.append(health.seconds)
        print(f"  fit {dataset + 1}, overlap {overlap}: {health.seconds:.1f} s")
    total = sum(
        len(batch["overlaps"]) * batch["companies"]
        for name, batch in c.BATCHES.items()
        if name != "pilot"
    )
    print(f"\nThe full experiment is {total} fits. At {np.mean(seconds):.0f} s each, about:")
    for workers in (1, 2, 4, 6, 8):
        if workers <= (os.cpu_count() or 1):
            hours = total * np.mean(seconds) / workers / 3600 * 1.2
            print(f"  {workers} worker{'s' if workers > 1 else ' '}  {hours:.1f} hours")
    print("Each worker needs about 1.5 GB of memory. Keep one core free for yourself.")


def check_saved(companies, batch="test"):
    """Re-fit a few saved companies on this computer and compare with the saved answers."""
    saved = read_raw(batch, "scores")
    start_worker(c.BATCHES[batch].get("prior", "base"))
    pairs = saved[["overlap", "dataset"]].drop_duplicates()
    print(f"{'overlap':>8}{'company':>9}   largest difference in P(gain > 0)")
    print(f"{'':20}{'regression':>12}{'Bayesian':>12}")
    for overlap, dataset in pairs.sample(companies).itertuples(index=False, name=None):
        old = saved[(saved.overlap == overlap) & (saved.dataset == dataset)]
        new = run_one((batch, overlap, dataset))["scores"]
        change = np.abs(old.p_gain.to_numpy() - new.p_gain.to_numpy())
        worst = [change[(old.model == m).to_numpy()].max() for m in (c.REGRESSION, c.BAYES)]
        print(f"{overlap:>8}{dataset:>9}{'':3}{worst[0]:>12.4f}{worst[1]:>12.4f}", flush=True)
    print(
        "\nThe regression should match to about 0.0001. The Bayesian model is sampled, so on"
        "\nanother computer differences of a few hundredths are normal."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    batches = [name for name in c.BATCHES if name != "pilot"]
    parser.add_argument("--batch", choices=batches)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="only the first N companies per overlap")
    parser.add_argument("--timing", action="store_true", help="time a few fits and stop")
    parser.add_argument("--check", type=int, metavar="N", help="re-fit N saved companies")
    options = parser.parse_args()
    if options.timing:
        time_fits()
    elif options.check:
        check_saved(options.check, options.batch or "test")
    elif options.batch:
        run_batch(options.batch, options.workers, options.limit)
        health_summary(options.batch)
        if options.batch == "control":
            control_check()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
