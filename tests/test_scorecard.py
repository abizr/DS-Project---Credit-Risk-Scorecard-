import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.leakage import CANDIDATE_FEATURES
from src.scorecard import fit_scorecard, odds_to_score
from src.split import time_split


@pytest.fixture(scope="module")
def data(features_df):
    s = time_split(features_df)
    feats = [c for c in CANDIDATE_FEATURES if c in features_df.columns]
    return s["train"], s["valid"], feats


@pytest.fixture(scope="module")
def card(data):
    train, _, feats = data
    return fit_scorecard(train, feats)


def test_pd_between_zero_and_one(card, data):
    pd_ = card.predict_pd(data[1])
    assert ((pd_ > 0) & (pd_ < 1)).all() and len(pd_) == len(data[1])


def test_higher_score_means_lower_pd_and_lower_bad_rate(card, data):
    valid = data[1]
    score, pd_ = card.score(valid), card.predict_pd(valid)
    assert spearmanr(score, pd_)[0] < -0.999
    assert spearmanr(score, valid["bad"])[0] < 0


def test_odds_to_score_base_and_pdo():
    assert odds_to_score(50, 600, 50, 20) == pytest.approx(600)
    assert odds_to_score(100, 600, 50, 20) == pytest.approx(620)
    assert odds_to_score(25, 600, 50, 20) == pytest.approx(580)


def test_score_matches_pd_through_scaling(card, data):
    valid = data[1]
    pd_ = card.predict_pd(valid)
    expected = odds_to_score((1 - pd_) / pd_, card.base_score, card.base_odds, card.pdo)
    assert np.allclose(card.score(valid), expected)


def test_handles_nan_and_unseen_category(card, data):
    valid = data[1].head(20).copy()
    valid.iloc[0, valid.columns.get_indexer(card.features_)] = np.nan
    valid.loc[valid.index[1], "purpose"] = "never_seen_before"
    assert np.isfinite(card.score(valid)).all()


def test_constant_and_low_iv_features_are_dropped(card, data):
    selected = set(card.points_table()["feature"]) - {"(intercept)"}
    assert "application_type" not in selected  # constant
    assert not selected & {"tax_liens", "acc_now_delinq"}
    iv = card.iv_table_.set_index("feature")["iv"]
    assert (iv[sorted(selected)] >= 0.02).all()


def test_selected_features_are_not_highly_correlated(card, data):
    woe = card.transform_woe(data[0])
    corr = woe.corr().abs().to_numpy()
    np.fill_diagonal(corr, 0)
    assert corr.max() <= 0.70 + 1e-9


def test_woe_coefficients_are_negative_for_bad_target(card):
    assert (card.coef_ < 0).all()


def test_fit_rejects_features_outside_allowlist(data):
    with pytest.raises(ValueError, match="total_pymnt"):
        fit_scorecard(data[0], ["dti", "total_pymnt"])


def test_train_statistics_come_from_train_only(card, data):
    train, valid, _ = data
    assert card.train_stats_["n_rows"] == len(train)
    assert card.train_stats_["numeric_medians"]["dti"] == pytest.approx(train["dti"].median())
    before = card.points_table().copy()
    card.score(valid)
    pd.testing.assert_frame_equal(before, card.points_table())


def test_points_table_columns_and_roundtrip(card, data, tmp_path):
    table = card.points_table()
    assert list(table.columns) == ["feature", "bin", "woe", "points"]
    assert "(intercept)" in set(table["feature"])
    joblib.dump(card, tmp_path / "card.joblib")
    again = joblib.load(tmp_path / "card.joblib")
    assert np.allclose(again.score(data[1]), card.score(data[1]))


def test_fit_raises_clear_error_when_no_feature_passes_iv(data):
    train, _, feats = data
    shuffled = train.assign(bad=np.random.default_rng(0).permutation(train["bad"].to_numpy()))
    with pytest.raises(ValueError, match="no feature"):
        fit_scorecard(shuffled, feats, iv_min=0.5)
