"""Shared pytest fixtures."""

import pytest

from src.synthetic import make_loans


@pytest.fixture(scope="session")
def loans_df():
    """Synthetic raw Lending Club style frame (36 and 60 month loans, all statuses)."""
    return make_loans(6000, seed=0)


@pytest.fixture(scope="session")
def spark():
    """One local Spark session shared by all tests (startup is slow)."""
    from src.features import get_spark

    session = get_spark("tests", driver_memory="1g")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def pipeline_dir(tmp_path_factory, loans_df):
    """Raw csv -> population parquet for a 6000 row synthetic sample."""
    from src.data import build_population

    d = tmp_path_factory.mktemp("pipe")
    raw = d / "accepted.csv"
    loans_df.to_csv(raw, index=False)
    build_population(raw, d / "population.parquet")
    return d


@pytest.fixture(scope="session")
def features_df(spark, pipeline_dir):
    """Population -> Spark feature table, read back with pandas."""
    import pandas as pd

    from src.features import build_features

    out = build_features(spark, pipeline_dir / "population.parquet", pipeline_dir / "features")
    return pd.read_parquet(out)


def _split_metrics(auc):
    return {"auc": auc, "gini": 2 * auc - 1, "ks": round(auc - 0.40, 3)}


@pytest.fixture
def sample_metrics():
    """A complete metrics dictionary shaped like reports/metrics.json (illustrative numbers)."""
    return {
        "run_metadata": {
            "git_commit": "abc1234",
            "date": "2026-12-20",
            "python": "3.12",
            "seed": 42,
            "smoke": False,
            "splits": {
                "train": {"n": 120000, "bads": 15000, "bad_rate": 0.125},
                "valid": {"n": 60000, "bads": 8400, "bad_rate": 0.140},
                "test": {"n": 90000, "bads": 13500, "bad_rate": 0.150},
            },
        },
        "validation": {
            "scorecard": {
                "train": _split_metrics(0.702),
                "valid": _split_metrics(0.695),
                "test": _split_metrics(0.688),
            },
            "lightgbm": {
                "train": _split_metrics(0.731),
                "valid": _split_metrics(0.699),
                "test": _split_metrics(0.692),
            },
            "benchmark": {"auc_model": 0.688, "auc_grade": 0.676},
            "gaps": {"train_valid_auc_gap": 0.007, "valid_test_auc_gap": 0.007},
        },
        "monitoring": {
            "score_psi_max": 0.083,
            "score_psi_status": "stable",
            "features_to_retrain": [],
            "latest_period": "2015Q4",
        },
        "strategy": {
            "lgd": 0.92,
            "cutoff": 601.0,
            "approval_rate": 0.64,
            "bad_rate_approved": 0.093,
            "base_bad_rate": 0.150,
            "expected_loss_rate": 0.071,
            "actual_loss_rate": 0.069,
            "n_bands": 5,
        },
        "leakage": [
            {
                "name": "L1 allowlist",
                "passed": True,
                "value": 28.0,
                "threshold": "all features allowed",
                "detail": "28 features",
            },
            {
                "name": "L5 single-feature AUC",
                "passed": True,
                "value": 0.61,
                "threshold": "<= 0.7",
                "detail": "ok",
            },
        ],
        "tables": {
            "calibration_scorecard_test": [
                {"bin": 1, "n": 9000, "mean_pd": 0.05, "bad_rate": 0.048},
                {"bin": 2, "n": 9000, "mean_pd": 0.30, "bad_rate": 0.312},
            ],
            "backtest_scorecard": [
                {"year": 2014, "n": 60000, "predicted_pd": 0.139, "actual_bad_rate": 0.140},
                {"year": 2015, "n": 90000, "predicted_pd": 0.146, "actual_bad_rate": 0.150},
            ],
            "bands_test": [
                {"band": 1, "score_min": 480.0, "score_max": 540.0, "n": 18000, "bad_rate": 0.30},
                {"band": 2, "score_min": 541.0, "score_max": 600.0, "n": 18000, "bad_rate": 0.16},
                {"band": 3, "score_min": 601.0, "score_max": 640.0, "n": 18000, "bad_rate": 0.11},
                {"band": 4, "score_min": 641.0, "score_max": 680.0, "n": 18000, "bad_rate": 0.07},
                {"band": 5, "score_min": 681.0, "score_max": 760.0, "n": 18000, "bad_rate": 0.04},
            ],
            "psi_score_by_period": [{"period": "2015Q1", "psi": 0.041, "status": "stable"}],
            "performance_by_quarter": [{"period": "2015Q1", "n": 22000, "auc": 0.690, "ks": 0.290}],
            "cutoff_curve_valid": [{"cutoff": 600.0, "approval_rate": 0.65, "bad_rate_approved": 0.10}],
            "financial_impact_test": [
                {
                    "cutoff": 601.0,
                    "approval_rate": 0.64,
                    "approved_exposure": 8.0e8,
                    "expected_loss": 5.7e7,
                    "expected_loss_rate": 0.071,
                    "actual_loss": 5.5e7,
                    "actual_loss_rate": 0.069,
                }
            ],
            "shap_top": [{"feature": "fico_avg", "mean_abs_shap": 0.31}],
            "iv_top": [{"feature": "fico_range_low", "iv": 0.27}],
        },
    }
