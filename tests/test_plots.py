import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src import plots


@pytest.fixture(scope="module")
def arrays():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    p = np.clip(0.25 * y + rng.random(800) * 0.75, 0.001, 0.999)
    return y, p


def test_apply_style_sets_consistent_palette():
    plots.apply_style()
    assert plots.CHAMPION != plots.CHALLENGER
    assert matplotlib.rcParams["axes.spines.top"] is False


def _check(path, title):
    from matplotlib.image import imread

    assert path.is_file() and path.stat().st_size > 2000
    assert imread(path).ndim == 3
    return title


def test_curve_plots_write_png(arrays, tmp_path):
    y, p = arrays
    _check(plots.plot_roc({"Scorecard": (y, p)}, "ROC title", tmp_path / "roc.png"), "")
    _check(plots.plot_ks(y, p, "KS title", tmp_path / "ks.png"), "")
    _check(
        plots.plot_score_distribution(
            pd.Series(p * 300 + 450), pd.Series(y), "Dist title", tmp_path / "dist.png"
        ),
        "",
    )
    cal = pd.DataFrame(
        {"bin": [1, 2, 3], "n": [10, 10, 10], "mean_pd": [0.1, 0.2, 0.3], "bad_rate": [0.12, 0.18, 0.33]}
    )
    _check(plots.plot_calibration(cal, "Cal title", tmp_path / "cal.png"), "")


def test_monitoring_and_strategy_plots_write_png(tmp_path):
    psi = pd.DataFrame(
        {"feature": ["a", "a", "b", "b"], "period": ["Q1", "Q2", "Q1", "Q2"], "psi": [0.02, 0.12, 0.3, 0.05]}
    )
    _check(plots.plot_psi(psi, 0.10, 0.25, "PSI title", tmp_path / "psi.png"), "")
    perf = pd.DataFrame(
        {"period": ["Q1", "Q2", "Q3"], "n": [1, 2, 3], "auc": [0.70, 0.69, 0.68], "ks": [0.3, 0.29, 0.28]}
    )
    _check(plots.plot_performance_trend(perf, "Trend title", tmp_path / "trend.png"), "")
    curve = pd.DataFrame(
        {"cutoff": [500, 600, 700], "approval_rate": [0.9, 0.6, 0.2], "bad_rate_approved": [0.2, 0.1, 0.05]}
    )
    _check(plots.plot_cutoff_curve(curve, 600.0, "Cut-off title", tmp_path / "cut.png"), "")
    bands = pd.DataFrame({"band": [1, 2, 3], "bad_rate": [0.3, 0.15, 0.05], "n": [1, 1, 1]})
    _check(plots.plot_band_bad_rate(bands, "Band title", tmp_path / "band.png"), "")


def test_importance_plots_write_png(tmp_path):
    shap_df = pd.DataFrame({"feature": ["a", "b"], "mean_abs_shap": [0.3, 0.1]})
    _check(plots.plot_shap(shap_df, "SHAP title", tmp_path / "shap.png"), "")
    pts = pd.DataFrame(
        {
            "feature": ["a", "a", "b", "b", "(intercept)"],
            "bin": ["x", "y", "x", "y", ""],
            "woe": [0.1, -0.2, 0.3, -0.1, np.nan],
            "points": [5.0, -8.0, 12.0, -4.0, 510.0],
        }
    )
    _check(plots.plot_scorecard_points(pts, "Points title", tmp_path / "pts.png"), "")
