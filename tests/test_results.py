"""The saved results: complete, untouched since they were made, and rebuildable."""

import numpy as np
import pandas as pd
import pytest

from src import config as c
from src.run_batch import RUN_LOG, fingerprint, raw_path, read_raw
from src.summarise import summarise_all
from src.tune import PATH as THRESHOLDS
from src.tune import tune_all

BATCHES = ["control", "calibration", "test", "hidden_demand", "wrong_prior"]
finished = all(raw_path(batch, "health").exists() for batch in BATCHES)
pytestmark = pytest.mark.skipif(not finished, reason="the experiment has not been run yet")


@pytest.mark.parametrize("batch", BATCHES)
def test_every_company_is_there_exactly_once(batch):
    fits = c.BATCHES[batch]["companies"] * len(c.BATCHES[batch]["overlaps"])
    scores, roi, health = (read_raw(batch, name) for name in ("scores", "roi", "health"))
    assert len(health) == fits
    assert len(scores) == fits * len(c.MODELS) * 20
    assert len(roi) == fits * len(c.MODELS) * 5
    key = ["overlap", "dataset", "model"]
    assert not health.duplicated(key[:2]).any()
    assert not scores.duplicated([*key, "from", "to"]).any()
    assert not roi.duplicated([*key, "channel"]).any()
    assert not scores.isna().any().any()


def test_calibration_and_test_share_no_company():
    def companies(batch):
        rows = read_raw(batch, "scores").query("overlap == 0 and model == @c.BAYES")
        return {tuple(gains) for _, gains in rows.groupby("dataset").true_gain}

    assert len(companies("calibration")) == len(companies("test")) == 300
    assert not companies("calibration") & companies("test")


def test_stress_batches_reuse_the_test_companies():
    for batch in ("hidden_demand", "wrong_prior"):
        overlaps = c.BATCHES[batch]["overlaps"]
        truth = read_raw("test", "scores").query("overlap in @overlaps").true_gain.to_numpy()
        assert np.array_equal(read_raw(batch, "scores").true_gain.to_numpy(), truth)


def test_thresholds_follow_from_the_calibration_batch():
    pd.testing.assert_frame_equal(pd.read_csv(THRESHOLDS), tune_all(), rtol=1e-4)


def test_predictions_and_thresholds_came_first():
    """The run log holds fingerprints taken when each batch started."""
    log = pd.read_csv(RUN_LOG)
    started = log[log.event.str.endswith("started")].groupby("event").last()
    predictions = fingerprint(c.ROOT / "predictions.md")
    for batch in ("calibration", "test", "hidden_demand", "wrong_prior"):
        assert started.loc[f"{batch} batch started", "predictions"] == predictions
    for batch in ("test", "hidden_demand", "wrong_prior"):
        assert started.loc[f"{batch} batch started", "thresholds"] == fingerprint(THRESHOLDS)


def test_summary_can_be_rebuilt_from_the_raw_files(tmp_path):
    for name in summarise_all(tmp_path):
        saved = pd.read_csv(c.SUMMARY / f"{name}.csv")
        rebuilt = pd.read_csv(tmp_path / f"{name}.csv")
        pd.testing.assert_frame_equal(saved, rebuilt, rtol=1e-4)
