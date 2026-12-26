import json

from src.metrics_io import load_metrics, update_metrics


def test_update_merges_sections_and_round_trips(tmp_path):
    update_metrics(tmp_path, "validation", {"scorecard": {"test": {"auc": 0.7}}})
    update_metrics(tmp_path, "monitoring", {"score_psi_max": 0.05})
    out = load_metrics(tmp_path)
    assert out["validation"]["scorecard"]["test"]["auc"] == 0.7 and out["monitoring"]["score_psi_max"] == 0.05
    assert (tmp_path / "reports" / "metrics.json").is_file()


def test_update_replaces_a_section_and_converts_numpy(tmp_path):
    import numpy as np

    update_metrics(tmp_path, "validation", {"a": np.float64(0.5), "n": np.int64(3)})
    update_metrics(tmp_path, "validation", {"b": 1.0})
    data = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert data["validation"] == {"b": 1.0}


def test_load_returns_empty_dict_when_missing(tmp_path):
    assert load_metrics(tmp_path) == {}


def test_update_with_merge_keeps_existing_keys(tmp_path):
    update_metrics(tmp_path, "tables", {"a": [1]})
    update_metrics(tmp_path, "tables", {"b": [2]}, merge=True)
    assert load_metrics(tmp_path)["tables"] == {"a": [1], "b": [2]}
