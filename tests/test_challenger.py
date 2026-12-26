import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.challenger import fit_lightgbm, predict_pd, shap_summary
from src.leakage import CANDIDATE_FEATURES
from src.split import time_split


@pytest.fixture(scope="module")
def data(features_df):
    s = time_split(features_df)
    feats = [c for c in CANDIDATE_FEATURES if c in features_df.columns]
    return s["train"], s["valid"], feats


@pytest.fixture(scope="module")
def model(data):
    return fit_lightgbm(data[0], data[1], data[2], seed=42)


def test_same_seed_same_predictions(model, data):
    again = fit_lightgbm(data[0], data[1], data[2], seed=42)
    assert np.allclose(predict_pd(model, data[1]), predict_pd(again, data[1]))


def test_auc_above_chance_on_synthetic_signal(model, data):
    assert roc_auc_score(data[1]["bad"], predict_pd(model, data[1])) > 0.6


def test_early_stopping_runs_on_valid(model):
    assert 0 < model.best_iteration_ < model.get_params()["n_estimators"]


def test_categories_come_from_train_only(model, data):
    assert model.cat_levels_["purpose"] == sorted(data[0]["purpose"].dropna().unique())


def test_unseen_category_and_all_missing_row_do_not_crash(model, data):
    valid = data[1].head(10).copy()
    valid.loc[valid.index[0], "purpose"] = "never_seen_before"
    valid.iloc[1, valid.columns.get_indexer(data[2])] = np.nan
    assert np.isfinite(predict_pd(model, valid)).all()


def test_rejects_features_outside_allowlist(data):
    with pytest.raises(ValueError, match="total_pymnt"):
        fit_lightgbm(data[0], data[1], ["dti", "total_pymnt"])


def test_shap_summary_covers_all_features_sorted(model, data):
    out = shap_summary(model, data[1], max_rows=300)
    assert list(out.columns) == ["feature", "mean_abs_shap"]
    assert set(out["feature"]) == set(model.features_)
    assert out["mean_abs_shap"].is_monotonic_decreasing and (out["mean_abs_shap"] >= 0).all()
