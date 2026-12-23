"""Stopping and resuming must never lose, repeat or half-save a company."""

import pandas as pd

from src import config as c
from src import run_batch


def save(batch, table, companies):
    rows = pd.DataFrame({"overlap": 0.8, "dataset": companies, "value": 1.0})
    rows.to_csv(run_batch.raw_path(batch, table), index=False)


def test_half_written_companies_are_cleared(tmp_path, monkeypatch):
    """Company 2 was being written when the run stopped, so it must be done again."""
    monkeypatch.setattr(c, "RAW", tmp_path)
    save("control", "scores", [0, 0, 1, 1, 2])
    save("control", "roi", [0, 1])
    save("control", "health", [0, 1])  # written last, so it lists only complete companies
    assert run_batch.already_done("control") == {(0.8, 0), (0.8, 1)}
    assert run_batch.read_raw("control", "scores").dataset.tolist() == [0, 0, 1, 1]


def test_nothing_counts_before_the_first_company_is_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RAW", tmp_path)
    save("control", "scores", [0])
    assert run_batch.already_done("control") == set()
    assert not run_batch.raw_path("control", "scores").exists()


def test_fingerprint_ignores_line_endings_but_not_words(tmp_path):
    unix, windows, edited = (tmp_path / name for name in ("a", "b", "c"))
    unix.write_bytes(b"one\ntwo\n")
    windows.write_bytes(b"one\r\ntwo\r\n")
    edited.write_bytes(b"one\ntwo!\n")
    assert run_batch.fingerprint(unix) == run_batch.fingerprint(windows)
    assert run_batch.fingerprint(unix) != run_batch.fingerprint(edited)
