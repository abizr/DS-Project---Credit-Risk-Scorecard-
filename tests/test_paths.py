import pytest

from src.paths import resolve_raw_csv, resolve_work_dir


def test_resolve_raw_csv_prefers_env(tmp_path, monkeypatch):
    f = tmp_path / "mine.csv"
    f.write_text("id\n")
    monkeypatch.setenv("RAW_CSV", str(f))
    assert resolve_raw_csv({"paths": {"raw_csv": "nope.csv"}}) == f


def test_resolve_raw_csv_uses_config_when_no_env(tmp_path, monkeypatch):
    monkeypatch.delenv("RAW_CSV", raising=False)
    f = tmp_path / "accepted.csv"
    f.write_text("id\n")
    assert resolve_raw_csv({"paths": {"raw_csv": str(f)}}, kaggle_input=tmp_path / "x") == f


def test_resolve_raw_csv_finds_kaggle_input_including_gz(tmp_path, monkeypatch):
    monkeypatch.delenv("RAW_CSV", raising=False)
    ds = tmp_path / "lending-club"
    ds.mkdir()
    f = ds / "accepted_2007_to_2018Q4.csv.gz"
    f.write_bytes(b"")
    cfg = {"paths": {"raw_csv": str(tmp_path / "missing.csv")}}
    assert resolve_raw_csv(cfg, kaggle_input=tmp_path) == f


def test_resolve_raw_csv_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("RAW_CSV", raising=False)
    cfg = {"paths": {"raw_csv": str(tmp_path / "missing.csv")}}
    with pytest.raises(FileNotFoundError) as err:
        resolve_raw_csv(cfg, kaggle_input=tmp_path / "kaggle")
    msg = str(err.value)
    assert "RAW_CSV" in msg and "missing.csv" in msg and "kaggle" in msg


def test_resolve_work_dir_env_and_default(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    assert resolve_work_dir({"paths": {"work_dir": "."}}) == tmp_path
    monkeypatch.delenv("WORK_DIR")
    assert resolve_work_dir({"paths": {"work_dir": "."}}).is_dir()
