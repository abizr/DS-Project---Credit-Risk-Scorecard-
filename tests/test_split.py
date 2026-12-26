import json

import pandas as pd
import pytest

from src.split import FrozenConfigMissingError, get_test, get_train_valid, time_split


@pytest.fixture
def frame():
    dates = pd.date_range("2011-06-01", "2016-02-01", freq="MS")
    return pd.DataFrame({"id": range(len(dates)), "issue_d": dates, "bad": 0})


def test_time_split_ranges(frame):
    s = time_split(frame)
    assert set(s) == {"train", "valid", "test"}
    assert s["train"]["issue_d"].min() == pd.Timestamp("2012-01-01")
    assert s["train"]["issue_d"].max() == pd.Timestamp("2013-12-01")
    assert s["valid"]["issue_d"].dt.year.unique().tolist() == [2014]
    assert s["test"]["issue_d"].dt.year.unique().tolist() == [2015]


def test_time_split_no_overlap_and_ordered(frame):
    s = time_split(frame)
    ids = [set(s[k]["id"]) for k in ("train", "valid", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert s["train"]["issue_d"].max() < s["valid"]["issue_d"].min() < s["test"]["issue_d"].min()


def test_get_train_valid_has_no_test_rows(frame):
    tv = get_train_valid(frame)
    assert set(tv) == {"train", "valid"}


def test_get_test_requires_freeze(frame, tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    with pytest.raises(FrozenConfigMissingError):
        get_test(frame)


def test_get_test_logs_access(frame, tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "frozen_config.json").write_text(json.dumps({"git_commit": "abc123"}))
    test = get_test(frame, caller="unit-test")
    assert test["issue_d"].dt.year.unique().tolist() == [2015]
    lines = (tmp_path / "reports" / "test_access.log").read_text().strip().splitlines()
    assert len(lines) == 1 and "unit-test" in lines[0] and "abc123" in lines[0]
    get_test(frame, caller="again")
    assert len((tmp_path / "reports" / "test_access.log").read_text().strip().splitlines()) == 2
