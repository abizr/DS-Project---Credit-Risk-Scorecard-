"""``make leakage``: gates L1-L10 on train and validation only. Exits non-zero if any gate fails."""

from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts._common import load_artifacts, load_features, load_models, reports_dir, scorecard_params, setup
from src.challenger import fit_lightgbm, predict_pd
from src.leakage_checks import (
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
from src.split import get_train_valid
from src.utils import get_logger

log = get_logger("leakage")


def main() -> None:
    cfg, work = setup()
    lk, seed = cfg["leakage"], cfg["seed"]
    s = get_train_valid(load_features(work))  # test rows are never loaded before the freeze
    train, valid = s["train"], s["valid"]
    card, lgbm = load_models(work)
    feats = load_artifacts(work)["features"]
    rep = reports_dir(work)

    def fit_card(tr, va, f):  # iv_min = 0: fit on noise so that the shuffle test is not trivially empty
        return fit_scorecard(tr, f, **{**scorecard_params(cfg), "iv_min": 0.0}).predict_pd(va)

    def fit_gbm(tr, va, f):  # early stopping must not see the real validation labels either
        shuffled_valid = va.assign(bad=np.random.default_rng(seed).permutation(va["bad"].to_numpy()))
        return predict_pd(fit_lightgbm(tr, shuffled_valid, f, seed=seed), va)

    results = [
        check_allowlist(feats),
        check_split_integrity(s, min_bads=lk["min_bads_per_split"]),
        check_train_only_fitting(card, train, valid),
    ]
    aucs = {
        "scorecard": label_shuffle_auc(train, valid, feats, fit_card, seed, max_rows=lk["shuffle_max_rows"]),
        "lightgbm": label_shuffle_auc(train, valid, feats, fit_gbm, seed, max_rows=lk["shuffle_max_rows"]),
    }
    results.append(check_label_shuffle(aucs, lk["label_shuffle_auc_band"]))
    table = single_feature_auc(train, valid, feats)
    table.to_csv(rep / "single_feature_auc.csv", index=False)
    results.append(check_single_feature_auc(table, lk["single_feature_auc_max"]))
    rel = feature_int_rate_relation(train, valid, feats, seed)
    rel["corr_table"].to_csv(rep / "int_rate_correlation.csv", index=False)
    results.append(check_int_rate_proxy(rel, lk["int_rate_corr_max"], lk["int_rate_r2_max"]))
    months = monthly_missing_rate(pd.concat([train, valid]), feats, min_rows=lk["min_month_rows"])
    months.to_csv(rep / "monthly_missing_rate.csv")
    results.append(check_monthly_availability(months, lk["monthly_missing_jump_pp"]))
    valid_auc = {}
    for name, predict in (("scorecard", card.predict_pd), ("lightgbm", lambda d: predict_pd(lgbm, d))):
        a_tr, a_va = (roc_auc_score(d["bad"], predict(d)) for d in (train, valid))
        valid_auc[f"{name}_valid"] = a_va
        gap = generalization_gap(
            a_tr, a_va, None, lk["train_valid_auc_gap_max"], lk["valid_test_auc_gap_max"]
        )
        results.append(dataclasses.replace(gap, name=f"L8 generalization gap ({name})"))
    iv = card.iv_table_[card.iv_table_["feature"].isin(card.features_)]
    results.append(
        attribution_concentration(
            pd.read_csv(rep / "shap_valid.csv"), iv, lk["shap_top_share_max"], lk["iv_suspicious"]
        )
    )
    results.append(plausibility(valid_auc, lk["oot_auc_investigate_above"]))

    (rep / "leakage_checks.json").write_text(
        json.dumps({"stage": "pre-test", "results": [r.to_dict() for r in results]}, indent=2)
    )
    for r in results:
        log.info(
            "%-38s %s  value=%s  rule=%s | %s",
            r.name,
            "PASS" if r.passed else "FAIL",
            "n/a" if r.value is None else f"{r.value:.3f}",
            r.threshold,
            r.detail,
        )
    failed = [r.name for r in results if not r.passed]
    if failed:
        sys.exit(f"leakage gates failed: {failed}")


if __name__ == "__main__":
    main()
