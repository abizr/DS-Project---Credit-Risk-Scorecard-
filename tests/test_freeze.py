import hashlib
import json

import pytest

from src.freeze import freeze, sha256_file


@pytest.fixture
def work(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "scorecard.joblib").write_bytes(b"model-bytes")
    (tmp_path / "models" / "train_artifacts.json").write_text(
        json.dumps(
            {"features": ["dti"], "lgbm_params": {"num_leaves": 15}, "files": ["models/scorecard.joblib"]}
        )
    )
    return tmp_path


def _write_checks(work, passed):
    results = [{"name": "L1", "passed": True}, {"name": "L5", "passed": passed}]
    (work / "reports" / "leakage_checks.json").write_text(json.dumps({"results": results}))


def test_sha256_matches_hashlib(work):
    p = work / "models" / "scorecard.joblib"
    assert sha256_file(p) == hashlib.sha256(b"model-bytes").hexdigest()


def test_freeze_refuses_when_a_gate_failed(work):
    _write_checks(work, passed=False)
    with pytest.raises(RuntimeError, match="L5"):
        freeze(work, extra={})
    assert not (work / "reports" / "frozen_config.json").exists()


def test_freeze_refuses_without_leakage_report(work):
    with pytest.raises(FileNotFoundError):
        freeze(work, extra={})


def test_freeze_writes_expected_content(work):
    _write_checks(work, passed=True)
    path = freeze(work, extra={"cutoff_score": 612, "band_edges": [1, 2]}, git_commit="abc123")
    cfg = json.loads(path.read_text())
    assert cfg["git_commit"] == "abc123" and cfg["features"] == ["dti"]
    assert cfg["files_sha256"]["models/scorecard.joblib"] == hashlib.sha256(b"model-bytes").hexdigest()
    assert cfg["cutoff_score"] == 612 and cfg["band_edges"] == [1, 2]
    assert cfg["cutoff_method"].startswith("lowest cutoff on validation")
