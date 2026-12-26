import numpy as np
import pandas as pd
import pytest

from src.validate import backtest_by_year, benchmark_vs_grade, calibration_table, discrimination_metrics, psi

RNG = np.random.default_rng(7)


def test_perfect_predictor_auc_one_gini_one_ks_one():
    y = np.array([0, 0, 0, 1, 1, 1])
    m = discrimination_metrics(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]))
    assert (
        m["auc"] == pytest.approx(1.0) and m["gini"] == pytest.approx(1.0) and m["ks"] == pytest.approx(1.0)
    )


def test_random_predictor_is_near_chance():
    y = RNG.integers(0, 2, 5000)
    m = discrimination_metrics(y, RNG.random(5000))
    assert abs(m["auc"] - 0.5) < 0.05 and m["ks"] < 0.1


def test_gini_equals_two_auc_minus_one_and_ks_in_unit_interval():
    y = RNG.integers(0, 2, 500)
    p = np.clip(0.3 * y + RNG.random(500) * 0.7, 0, 1)
    m = discrimination_metrics(y, p)
    assert m["gini"] == pytest.approx(2 * m["auc"] - 1) and 0 <= m["ks"] <= 1


def test_psi_identical_is_zero():
    x = pd.Series(RNG.normal(size=3000))
    assert psi(x, x.copy()) < 1e-9


def test_psi_shifted_distribution_is_above_retrain_threshold():
    a, b = pd.Series(RNG.normal(0, 1, 5000)), pd.Series(RNG.normal(1.5, 1, 5000))
    assert psi(a, b) > 0.25


def test_psi_empty_bin_is_finite():
    a = pd.Series(RNG.normal(0, 1, 2000))
    b = pd.Series(np.full(500, 10.0))  # all mass outside the expected range
    value = psi(a, b)
    assert np.isfinite(value) and value > 0.25


def test_psi_handles_missing_values_and_categories():
    a = pd.Series([1.0, 2.0, np.nan, 3.0] * 300)
    assert psi(a, a.copy()) < 1e-9
    c1, c2 = pd.Series(["a", "b", "c"] * 200), pd.Series(["a", "a", "d"] * 200)
    assert psi(c1, c2) > 0.25 and np.isfinite(psi(c1, c2))


def test_calibration_table_shape_and_columns():
    p = RNG.random(2000)
    y = (RNG.random(2000) < p).astype(int)
    t = calibration_table(y, p, n_bins=10)
    assert list(t.columns) == ["bin", "n", "mean_pd", "bad_rate"] and len(t) == 10
    assert t["n"].sum() == 2000
    assert np.allclose(t["mean_pd"], t["bad_rate"], atol=0.12)
    assert t["mean_pd"].is_monotonic_increasing


def test_backtest_by_year_compares_predicted_and_actual():
    df = pd.DataFrame(
        {
            "issue_year": [2014] * 4 + [2015] * 4,
            "bad": [0, 0, 1, 1, 0, 0, 0, 1],
            "pd_hat": [0.2, 0.2, 0.8, 0.8, 0.1, 0.1, 0.1, 0.5],
        }
    )
    t = backtest_by_year(df, "pd_hat").set_index("year")
    assert list(backtest_by_year(df, "pd_hat").columns) == ["year", "n", "predicted_pd", "actual_bad_rate"]
    assert t.loc[2014, "actual_bad_rate"] == 0.5 and t.loc[2015, "n"] == 4
    assert t.loc[2014, "predicted_pd"] == pytest.approx(0.5)


def test_benchmark_orders_grades_a_to_g_by_risk():
    grades = np.array(list("ABCDEFG") * 200)
    rank = np.array([1, 2, 3, 4, 5, 6, 7] * 200)
    y = (RNG.random(1400) < rank * 0.1).astype(int)
    df = pd.DataFrame({"grade": grades, "bad": y, "pd_hat": rank * 0.1 + RNG.normal(0, 0.05, 1400)})
    out = benchmark_vs_grade(df, "pd_hat")
    assert set(out) == {"auc_model", "auc_grade"}
    assert out["auc_grade"] > 0.6  # A (best) must map to the lowest risk, G to the highest
