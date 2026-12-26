import duckdb
import numpy as np
import pandas as pd

from src.features import build_features
from src.leakage import assert_allowed_features, feature_columns


def test_kept_identifier_target_and_audit_columns(features_df):
    assert {"id", "issue_d", "issue_year", "bad", "grade", "int_rate", "funded_amnt", "recoveries"} <= set(
        features_df.columns
    )


def test_output_has_no_leakage_columns(features_df):
    cols = set(features_df.columns)
    assert not cols & {"total_pymnt", "loan_status", "out_prncp", "last_pymnt_d", "open_acc_6m"}
    assert_allowed_features(feature_columns(features_df.columns))


def test_installment_and_payment_to_income_not_in_features(features_df):
    assert "installment" not in features_df.columns
    assert "payment_to_income" not in features_df.columns


def test_loan_to_income_value(features_df):
    ok = features_df["annual_inc"] > 0
    expect = features_df.loc[ok, "loan_amnt"] / features_df.loc[ok, "annual_inc"]
    assert np.allclose(features_df.loc[ok, "loan_to_income"], expect)


def test_zero_income_gives_null_not_inf(spark, pipeline_dir, tmp_path):
    pop = pd.read_parquet(pipeline_dir / "population.parquet")
    pop.loc[pop.index[:3], "annual_inc"] = 0.0
    pop.to_parquet(tmp_path / "pop0.parquet")
    out = pd.read_parquet(build_features(spark, tmp_path / "pop0.parquet", tmp_path / "f0"))
    zero_ids = pop.loc[pop.index[:3], "id"]
    sub = out[out["id"].isin(zero_ids)]
    assert sub["loan_to_income"].isna().all()
    assert not np.isinf(out["loan_to_income"].dropna()).any()


def test_fico_avg_and_credit_history(features_df):
    assert np.allclose(
        features_df["fico_avg"], (features_df["fico_range_low"] + features_df["fico_range_high"]) / 2
    )
    assert features_df["credit_history_years"].between(0, 60).all()


def test_emp_length_is_numeric_years(features_df, pipeline_dir):
    assert features_df["emp_length"].dropna().between(0, 10).all()
    pop = duckdb.sql(
        f"select id, emp_length as raw from read_parquet('{pipeline_dir}/population.parquet')"
    ).df()
    m = features_df[["id", "emp_length"]].merge(pop, on="id")
    assert (m.loc[m["raw"] == "< 1 year", "emp_length"] == 0).all()
    assert (m.loc[m["raw"] == "10+ years", "emp_length"] == 10).all()
    assert m.loc[m["raw"] == "n/a", "emp_length"].isna().all()
