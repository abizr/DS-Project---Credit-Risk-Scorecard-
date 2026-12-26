"""``make evaluate``: the only place that evaluates the out-of-time test set. Run once, after ``make freeze``."""

from __future__ import annotations

import json
import sys

import pandas as pd

from scripts._common import (
    load_features,
    load_models,
    processed_dir,
    reports_dir,
    run_metadata,
    score_frame,
    setup,
)
from src import plots
from src.freeze import sha256_file
from src.leakage_checks import check_split_integrity, generalization_gap, plausibility
from src.metrics_io import update_metrics
from src.split import get_test, get_train_valid
from src.utils import get_logger
from src.validate import backtest_by_year, benchmark_vs_grade, calibration_table, discrimination_metrics

log = get_logger("evaluate")
MODELS = (("scorecard", "pd_scorecard"), ("lightgbm", "pd_lgbm"))


def main() -> None:
    cfg, work = setup()
    lk, rep = cfg["leakage"], reports_dir(work)
    tv = get_train_valid(load_features(work))
    test = get_test(
        load_features(work, include_test=True), caller="final_evaluation.py"
    )  # raises before freeze
    frozen = json.loads((rep / "frozen_config.json").read_text())
    changed = [f for f, h in frozen["files_sha256"].items() if sha256_file(work / f) != h]
    if changed:
        sys.exit(f"model files changed since the freeze: {changed}")
    card, lgbm = load_models(work)
    splits = {"train": tv["train"], "valid": tv["valid"], "test": test}
    scored = {k: score_frame(card, lgbm, v) for k, v in splits.items()}

    validation = {
        m: {k: discrimination_metrics(d["bad"], d[col]) for k, d in scored.items()} for m, col in MODELS
    }
    sc = validation["scorecard"]
    validation["benchmark"] = benchmark_vs_grade(scored["test"], "pd_scorecard")
    validation["gaps"] = {
        "train_valid_auc_gap": sc["train"]["auc"] - sc["valid"]["auc"],
        "valid_test_auc_gap": sc["valid"]["auc"] - sc["test"]["auc"],
    }
    all_rows = pd.concat(scored.values(), ignore_index=True)
    shap_top = pd.read_csv(rep / "shap_valid.csv").head(10)
    iv = card.iv_table_[card.iv_table_["feature"].isin(card.features_)].head(10)
    tables = {
        "calibration_scorecard_test": calibration_table(
            scored["test"]["bad"], scored["test"]["pd_scorecard"]
        ),
        "backtest_scorecard": backtest_by_year(all_rows, "pd_scorecard"),
        "shap_top": shap_top,
        "iv_top": iv,
    }

    post = [check_split_integrity(splits, min_bads=lk["min_bads_per_split"])]
    for name, _ in MODELS:
        m = validation[name]
        gap = generalization_gap(
            m["train"]["auc"],
            m["valid"]["auc"],
            m["test"]["auc"],
            lk["train_valid_auc_gap_max"],
            lk["valid_test_auc_gap_max"],
        )
        post.append(type(gap)(**{**gap.to_dict(), "name": f"L8 generalization gap ({name}) incl. test"}))
    post.append(
        plausibility(
            {f"{n}_{k}": validation[n][k]["auc"] for n, _ in MODELS for k in ("valid", "test")},
            lk["oot_auc_investigate_above"],
        )
    )
    checks = json.loads((rep / "leakage_checks.json").read_text())
    checks["post_test_results"] = [r.to_dict() for r in post]
    (rep / "leakage_checks.json").write_text(json.dumps(checks, indent=2))

    update_metrics(work, "run_metadata", run_metadata(cfg, splits))
    update_metrics(work, "validation", validation)
    update_metrics(work, "tables", tables, merge=True)
    update_metrics(work, "leakage", checks["results"] + checks["post_test_results"])
    keep = [
        "id",
        "issue_d",
        "issue_year",
        "bad",
        "score",
        "pd_scorecard",
        "pd_lgbm",
        "funded_amnt",
        "recoveries",
        "grade",
        "int_rate",
    ]
    pd.concat([d[keep].assign(split=k) for k, d in scored.items()]).to_parquet(
        processed_dir(work) / "predictions.parquet"
    )

    t, fig = scored["test"], rep / "figures"
    sc_m = validation["scorecard"]["test"]
    plots.plot_roc(
        {"Scorecard": (t["bad"], t["pd_scorecard"]), "LightGBM": (t["bad"], t["pd_lgbm"])},
        f"Out-of-time ROC: scorecard AUC {sc_m['auc']:.3f}",
        fig / "roc_test.png",
    )
    plots.plot_ks(
        t["bad"],
        t["pd_scorecard"],
        f"Scorecard KS {sc_m['ks']:.3f} on the out-of-time test",
        fig / "ks_test.png",
    )
    plots.plot_calibration(
        tables["calibration_scorecard_test"],
        "Predicted PD tracks the observed bad rate",
        fig / "calibration_test.png",
    )
    plots.plot_score_distribution(
        t["score"], t["bad"], "Bad loans sit at lower scores", fig / "score_distribution_test.png"
    )
    plots.plot_shap(shap_top, "What drives the LightGBM challenger", fig / "shap.png")
    plots.plot_scorecard_points(
        card.points_table(), "Scorecard: how far each variable moves the score", fig / "scorecard_points.png"
    )
    failed = [r.name for r in post if not r.passed]
    for r in post:
        log.info("%-48s %s | %s", r.name, "PASS" if r.passed else "FAIL", r.detail)
    if failed:
        sys.exit(f"post-test gates failed: {failed}. Investigate before reporting.")


if __name__ == "__main__":
    main()
