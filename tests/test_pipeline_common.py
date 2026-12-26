import json

import pandas as pd
import pytest

from scripts._common import load_features, score_frame
from src.split import FrozenConfigMissingError


@pytest.fixture
def work(tmp_path, features_df):
    d = tmp_path / "data" / "processed" / "features"
    d.mkdir(parents=True)
    features_df.to_parquet(d / "part-0.parquet")
    (tmp_path / "reports").mkdir()
    return tmp_path


def test_load_features_excludes_test_rows_by_default(work):
    df = load_features(work)
    assert pd.api.types.is_datetime64_any_dtype(df["issue_d"])
    assert df["issue_d"].max() <= pd.Timestamp("2014-12-31") and not df.empty


def test_load_features_with_test_requires_freeze(work):
    with pytest.raises(FrozenConfigMissingError):
        load_features(work, include_test=True)
    (work / "reports" / "frozen_config.json").write_text(json.dumps({"git_commit": "x"}))
    assert load_features(work, include_test=True)["issue_d"].dt.year.max() == 2015


def test_score_frame_adds_score_and_both_pds(features_df):
    from src.challenger import fit_lightgbm
    from src.leakage import feature_columns
    from src.scorecard import fit_scorecard
    from src.split import time_split

    s = time_split(features_df)
    feats = feature_columns(features_df.columns)
    out = score_frame(
        fit_scorecard(s["train"], feats), fit_lightgbm(s["train"], s["valid"], feats), s["valid"]
    )
    assert {"score", "pd_scorecard", "pd_lgbm"} <= set(out.columns) and len(out) == len(s["valid"])
