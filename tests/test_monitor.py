import numpy as np
import pandas as pd
import pytest

from src.monitor import performance_by_period, psi_report, quarter_label, retrain_status


def test_status_boundaries():
    assert retrain_status(0.0999) == "stable"
    assert retrain_status(0.10) == "watch"
    assert retrain_status(0.25) == "watch"
    assert retrain_status(0.2501) == "retrain"


def test_quarter_label():
    s = pd.Series(pd.to_datetime(["2014-01-15", "2014-04-01", "2015-12-31"]))
    assert quarter_label(s).tolist() == ["2014Q1", "2014Q2", "2015Q4"]


@pytest.fixture
def frame():
    rng = np.random.default_rng(3)
    base = pd.DataFrame({"period": "train", "x": rng.normal(0, 1, 3000), "c": rng.choice(["a", "b"], 3000)})
    stable = pd.DataFrame(
        {"period": "2014Q1", "x": rng.normal(0, 1, 1500), "c": rng.choice(["a", "b"], 1500)}
    )
    drift = pd.DataFrame({"period": "2014Q2", "x": rng.normal(2, 1, 1500), "c": rng.choice(["a", "b"], 1500)})
    return pd.concat([base, stable, drift], ignore_index=True)


def test_psi_report_baseline_is_zero_and_has_one_row_per_feature_period(frame):
    rep = psi_report(frame, ["x", "c"], "period", "train")
    assert list(rep.columns) == ["feature", "period", "psi", "status"]
    assert len(rep) == 2 * 3
    assert (rep.loc[rep["period"] == "train", "psi"] < 1e-9).all()


def test_psi_report_flags_the_drifted_period_only(frame):
    rep = psi_report(frame, ["x"], "period", "train").set_index("period")
    assert rep.loc["2014Q1", "status"] == "stable"
    assert rep.loc["2014Q2", "status"] == "retrain"


def test_performance_by_period_has_one_row_per_period():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 600)
    df = pd.DataFrame(
        {
            "period": ["2014Q1"] * 300 + ["2014Q2"] * 300,
            "bad": y,
            "pd_hat": np.clip(0.3 * y + rng.random(600) * 0.7, 0, 1),
        }
    )
    out = performance_by_period(df, "pd_hat", "bad", "period")
    assert list(out.columns) == ["period", "n", "auc", "ks"] and len(out) == 2
    assert (out["auc"] > 0.6).all()


def test_performance_with_a_single_class_period_gives_nan_not_error():
    df = pd.DataFrame({"period": ["Q1"] * 4, "bad": [0, 0, 0, 0], "pd_hat": [0.1, 0.2, 0.3, 0.4]})
    out = performance_by_period(df, "pd_hat", "bad", "period")
    assert out["auc"].isna().all() and out["n"].iloc[0] == 4
