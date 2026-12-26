"""``make train``: fit the scorecard (champion) and LightGBM (challenger) on train; valid only for tuning."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from scripts._common import load_features, reports_dir, scorecard_params, setup
from src.challenger import fit_lightgbm, predict_pd, shap_summary
from src.leakage import assert_allowed_features, feature_columns
from src.scorecard import fit_scorecard
from src.split import get_train_valid
from src.strategy import empirical_lgd
from src.utils import get_logger

log = get_logger("train")


def main() -> None:
    cfg, work = setup()
    df = load_features(work)
    feats = feature_columns(df.columns, cfg["features"]["exclude"])
    assert_allowed_features(feats)
    s = get_train_valid(df)
    train, valid = s["train"], s["valid"]
    card = fit_scorecard(train, feats, **scorecard_params(cfg))
    lgbm = fit_lightgbm(train, valid, feats, seed=cfg["seed"])
    (work / "models").mkdir(exist_ok=True)
    joblib.dump(card, work / "models" / "scorecard.joblib")
    joblib.dump(lgbm, work / "models" / "lgbm.joblib")
    rep = reports_dir(work)
    card.points_table().to_csv(rep / "scorecard_points.csv", index=False)
    card.iv_table_.to_csv(rep / "iv_table.csv", index=False)
    shap_summary(lgbm, valid, seed=cfg["seed"]).to_csv(rep / "shap_valid.csv", index=False)
    n_bands = cfg["strategy"]["n_bands"]
    edges = np.quantile(
        card.score(train), np.arange(1, n_bands) / n_bands
    ).tolist()  # band edges from train only
    params = lgbm.get_params()
    artifacts = {
        "features": feats,
        "scorecard_features": card.features_,
        "band_edges": edges,
        "lgd": empirical_lgd(train),
        "lgbm_params": {k: params[k] for k in ("num_leaves", "learning_rate", "min_child_samples")}
        | {"best_iteration": int(lgbm.best_iteration_)},
        "files": ["models/scorecard.joblib", "models/lgbm.joblib"],
    }
    (work / "models" / "train_artifacts.json").write_text(json.dumps(artifacts, indent=2))
    for name, model_pd in (("scorecard", card.predict_pd), ("lightgbm", lambda d: predict_pd(lgbm, d))):
        log.info(
            "%s AUC train %.3f valid %.3f",
            name,
            roc_auc_score(train["bad"], model_pd(train)),
            roc_auc_score(valid["bad"], model_pd(valid)),
        )


if __name__ == "__main__":
    main()
