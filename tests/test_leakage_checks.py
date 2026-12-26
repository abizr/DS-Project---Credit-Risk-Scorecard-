import numpy as np
import pandas as pd
import pytest

from src.leakage import CANDIDATE_FEATURES
from src.leakage_checks import (
    CheckResult,
    attribution_concentration,
    check_allowlist,
    check_int_rate_proxy,
    check_label_shuffle,
    check_monthly_availability,
    check_single_feature_auc,
    check_split_integrity,
    check_train_only_fitting,
    feature_int_rate_relation,
    generalization_gap,
    label_shuffle_auc,
    monthly_missing_rate,
    plausibility,
    single_feature_auc,
)
from src.scorecard import fit_scorecard
from src.split import time_split
from src.synthetic import make_loans


def _resolved(n=4000, seed=21, inject_leak=False):
    df = make_loans(n, seed, inject_leak)
    df = df[
        (df["term"] == " 36 months") & df["loan_status"].isin(["Fully Paid", "Charged Off", "Default"])
    ].copy()
    df["bad"] = df["loan_status"].isin(["Charged Off", "Default"]).astype(int)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def frame():
    return _resolved()


@pytest.fixture(scope="module")
def splits(frame):
    return time_split(frame)


def test_check_result_serialises():
    r = CheckResult("L0", True, 0.5, "<= 1", "fine")
    assert r.to_dict() == {"name": "L0", "passed": True, "value": 0.5, "threshold": "<= 1", "detail": "fine"}


def test_l1_allowlist_passes_and_rejects_forbidden():
    assert check_allowlist(["dti", "fico_avg"]).passed
    bad = check_allowlist(["dti", "total_pymnt", "installment", "grade"])
    assert not bad.passed and "total_pymnt" in bad.detail and "installment" in bad.detail


def test_l2_split_integrity_passes_on_clean_splits(splits):
    assert check_split_integrity(splits, min_bads=50).passed


def test_l2_detects_id_shared_across_splits(splits):
    dirty = {k: v.copy() for k, v in splits.items()}
    dirty["valid"].loc[dirty["valid"].index[0], "id"] = dirty["train"]["id"].iloc[0]
    res = check_split_integrity(dirty, min_bads=50)
    assert not res.passed and "id" in res.detail


def test_l2_detects_wrong_time_order(splits):
    swapped = {"train": splits["valid"], "valid": splits["train"], "test": splits["test"]}
    assert not check_split_integrity(swapped, min_bads=50).passed


def test_l2_enforces_minimum_bads(splits):
    assert not check_split_integrity(splits, min_bads=10**6).passed


def test_l3_passes_when_fitted_on_train_only(splits):
    feats = [c for c in CANDIDATE_FEATURES if c in splits["train"].columns]
    card = fit_scorecard(splits["train"], feats)
    assert check_train_only_fitting(card, splits["train"], splits["valid"]).passed


def test_l3_fails_when_fitted_on_train_plus_valid(splits):
    feats = [c for c in CANDIDATE_FEATURES if c in splits["train"].columns]
    card = fit_scorecard(pd.concat([splits["train"], splits["valid"]]), feats)
    res = check_train_only_fitting(card, splits["train"], splits["valid"])
    assert not res.passed and "n_rows" in res.detail


def test_l4_label_shuffle_is_near_chance_for_an_honest_model(splits):
    feats = [c for c in CANDIDATE_FEATURES if c in splits["train"].columns]

    def fit_predict(tr, va, f):
        return fit_scorecard(tr, f).predict_pd(va)

    auc = label_shuffle_auc(splits["train"], splits["valid"], feats, fit_predict, seed=42)
    assert 0.40 < auc < 0.60
    assert check_label_shuffle({"scorecard": auc}, [0.40, 0.60]).passed


def test_l4_flags_a_pipeline_that_peeks_at_validation_labels(splits):
    feats = ["dti"]

    def cheating(tr, va, f):
        return va["bad"].to_numpy() + np.random.default_rng(0).normal(0, 0.1, len(va))

    auc = label_shuffle_auc(splits["train"], splits["valid"], feats, cheating, seed=42)
    res = check_label_shuffle({"cheater": auc}, [0.40, 0.60])
    assert auc > 0.9 and not res.passed


def test_l4_shuffle_is_deterministic_for_a_seed(splits):
    def fp(tr, va, f):
        return tr["bad"].mean() + va["dti"].to_numpy() * 0

    a = label_shuffle_auc(splits["train"], splits["valid"], ["dti"], fp, seed=1)
    b = label_shuffle_auc(splits["train"], splits["valid"], ["dti"], fp, seed=1)
    assert a == b


def test_l5_flags_a_target_proxy_but_not_honest_features():
    df = _resolved(6000, 22, inject_leak=True)
    s = time_split(df)
    table = single_feature_auc(s["train"], s["valid"], ["leaky_feature", "dti", "fico_range_low", "purpose"])
    leaky = table.set_index("feature").loc["leaky_feature"]
    assert leaky["auc_train"] > 0.9 and leaky["auc_valid"] > 0.9
    res = check_single_feature_auc(table, 0.70)
    assert not res.passed and "leaky_feature" in res.detail
    assert check_single_feature_auc(table[table["feature"] != "leaky_feature"], 0.70).passed


def test_l6_flags_proxy_of_int_rate_by_correlation_and_by_nonlinear_fit(splits):
    train, valid = splits["train"].copy(), splits["valid"].copy()
    for d in (train, valid):
        d["rate_copy"] = d["int_rate"] + np.random.default_rng(0).normal(0, 0.2, len(d))
        d["rate_scrambled"] = (d["int_rate"].round(0) * 7919) % 101  # low linear corr, still one-to-one
    rel = feature_int_rate_relation(train, valid, ["rate_copy", "dti"])
    assert not check_int_rate_proxy(rel, 0.80, 0.70).passed
    wave = feature_int_rate_relation(train, valid, ["rate_scrambled"])
    assert wave["max_abs_corr"] < 0.5 and wave["r2"] > 0.70
    assert not check_int_rate_proxy(wave, 0.99, 0.70).passed
    honest = feature_int_rate_relation(train, valid, ["dti", "annual_inc"])
    assert check_int_rate_proxy(honest, 0.80, 0.70).passed


def test_l7_flags_feature_that_appears_mid_period():
    months = pd.date_range("2012-01-01", periods=24, freq="MS").repeat(300)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"issue_d": months, "dti": rng.normal(size=len(months))})
    df["late_col"] = np.where(df["issue_d"] >= "2013-01-01", 1.0, np.nan)
    table = monthly_missing_rate(df, ["dti", "late_col"], min_rows=200)
    res = check_monthly_availability(table, 30)
    assert not res.passed and "late_col" in res.detail
    assert check_monthly_availability(table[["dti"]], 30).passed


def test_l7_ignores_thin_months():
    df = pd.DataFrame(
        {
            "issue_d": pd.to_datetime(["2012-01-01"] * 5 + ["2012-02-01"] * 400),
            "x": [np.nan] * 5 + [1.0] * 400,
        }
    )
    assert len(monthly_missing_rate(df, ["x"], min_rows=200)) == 1


def test_l8_generalization_gaps():
    assert generalization_gap(0.70, 0.69).passed
    assert not generalization_gap(0.80, 0.69).passed
    res = generalization_gap(0.70, 0.69, 0.65)
    assert not res.passed and "valid-test" in res.detail


def test_l9_attribution_concentration():
    shap_ok = pd.DataFrame({"feature": list("abc"), "mean_abs_shap": [0.3, 0.3, 0.4]})
    shap_bad = pd.DataFrame({"feature": list("abc"), "mean_abs_shap": [0.8, 0.1, 0.1]})
    iv_ok = pd.DataFrame({"feature": list("abc"), "iv": [0.3, 0.2, 0.1]})
    iv_bad = pd.DataFrame({"feature": list("abc"), "iv": [0.9, 0.2, 0.1]})
    assert attribution_concentration(shap_ok, iv_ok, 0.40, 0.50).passed
    assert not attribution_concentration(shap_bad, iv_ok, 0.40, 0.50).passed
    assert not attribution_concentration(shap_ok, iv_bad, 0.40, 0.50).passed


def test_l10_plausibility_flags_too_good_auc():
    assert plausibility({"valid": 0.70}, 0.72).passed
    res = plausibility({"valid": 0.70, "test": 0.78}, 0.72)
    assert not res.passed and "test" in res.detail
