import pytest

from src.leakage import (
    ALLOWED_FEATURES,
    BENCHMARK_COLUMNS,
    CANDIDATE_FEATURES,
    DERIVED_FEATURES,
    LEAKAGE_COLUMNS,
    assert_allowed_features,
    feature_columns,
)


def test_allowed_features_pass():
    assert_allowed_features(["dti", "annual_inc", "loan_to_income", "fico_avg"])


@pytest.mark.parametrize(
    "col",
    [
        "total_pymnt",
        "recoveries",
        "installment",
        "grade",
        "int_rate",
        "funded_amnt",
        "loan_status",
        "issue_d",
        "id",
        "addr_state",
    ],
)
def test_forbidden_columns_are_rejected(col):
    with pytest.raises(ValueError, match=col):
        assert_allowed_features(["dti", col])


def test_unknown_column_is_rejected_by_allowlist():
    with pytest.raises(ValueError, match="some_new_column"):
        assert_allowed_features(["some_new_column"])


def test_benchmark_columns_are_flagged_as_benchmark_only():
    with pytest.raises(ValueError, match="benchmark"):
        assert_allowed_features(["int_rate"])
    assert set(BENCHMARK_COLUMNS) == {"grade", "sub_grade", "int_rate"}


def test_leakage_list_and_allowlist_are_disjoint():
    assert not set(LEAKAGE_COLUMNS) & set(ALLOWED_FEATURES)
    assert "installment" not in ALLOWED_FEATURES and "installment" in LEAKAGE_COLUMNS


def test_candidates_exclude_raw_date_and_include_derived():
    assert "earliest_cr_line" not in CANDIDATE_FEATURES
    assert set(DERIVED_FEATURES) <= set(CANDIDATE_FEATURES)


def test_feature_columns_keeps_only_candidates_in_order():
    cols = ["id", "dti", "total_pymnt", "loan_to_income", "bad", "grade"]
    assert feature_columns(cols) == ["dti", "loan_to_income"]


def test_feature_columns_can_exclude_candidates_without_touching_code():
    cols = ["dti", "tot_cur_bal", "loan_to_income", "bad"]
    assert feature_columns(cols, exclude=["tot_cur_bal"]) == ["dti", "loan_to_income"]
    assert feature_columns(cols) == ["dti", "tot_cur_bal", "loan_to_income"]
