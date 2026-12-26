import os

from src.config import load_config
from src.utils import set_seed


def test_load_config_has_split_and_thresholds():
    cfg = load_config()
    assert cfg["split"]["train"] == ["2012-01-01", "2013-12-31"]
    assert cfg["leakage"]["single_feature_auc_max"] == 0.70
    assert cfg["seed"] == 42


def test_smoke_only_relaxes_sample_size_thresholds(monkeypatch):
    monkeypatch.setenv("SMOKE", "1")
    smoke, base = load_config(), load_config(smoke=False)
    changed = {k for k in base["leakage"] if smoke["leakage"][k] != base["leakage"][k]}
    assert changed <= {"min_bads_per_split", "label_shuffle_auc_band", "min_month_rows", "shuffle_max_rows"}
    assert smoke["split"] == base["split"] and smoke["scorecard"] == base["scorecard"]
    assert smoke["leakage"]["single_feature_auc_max"] == base["leakage"]["single_feature_auc_max"]


def test_set_seed_makes_numpy_reproducible():
    import numpy as np

    set_seed(42)
    a = np.random.rand(3)
    set_seed(42)
    assert (a == np.random.rand(3)).all()
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_config_has_an_empty_feature_exclusion_list():
    assert load_config(smoke=False)["features"]["exclude"] == []
