"""LightGBM challenger. Early stopping and the small hyper-parameter grid use the validation split only."""

from __future__ import annotations

import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.leakage import assert_allowed_features
from src.utils import get_logger

log = get_logger(__name__)
GRID = {"num_leaves": [7, 15], "learning_rate": [0.03, 0.05]}


def _is_categorical(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)


def model_frame(df: pd.DataFrame, features: list[str], cat_levels: dict[str, list[str]]) -> pd.DataFrame:
    """Model matrix; category levels are fixed by training, unseen values become missing."""
    x = df[features].copy()
    for col, levels in cat_levels.items():
        x[col] = pd.Categorical(x[col].astype(object), categories=levels)
    for col in x.columns.difference(list(cat_levels)):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    return x


def fit_lightgbm(
    train: pd.DataFrame, valid: pd.DataFrame, features: list[str], target: str = "bad", seed: int = 42
) -> lgb.LGBMClassifier:
    """Fit the challenger on ``train``; choose grid point and tree count on ``valid`` AUC.

    The returned model carries ``features_`` and ``cat_levels_`` (levels learned from train).

    Raises:
        ValueError: If a feature is not on the allowlist.
    """
    assert_allowed_features(features)
    levels = {
        f: sorted(train[f].dropna().astype(str).unique()) for f in features if _is_categorical(train[f])
    }
    x_tr, x_va = model_frame(train, features, levels), model_frame(valid, features, levels)
    best, best_auc = None, -1.0
    for leaves, lr in itertools.product(GRID["num_leaves"], GRID["learning_rate"]):
        model = lgb.LGBMClassifier(
            n_estimators=1000,
            num_leaves=leaves,
            learning_rate=lr,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        model.fit(
            x_tr,
            train[target],
            eval_set=[(x_va, valid[target])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        auc = roc_auc_score(valid[target], model.predict_proba(x_va)[:, 1])
        if auc > best_auc:
            best, best_auc = model, auc
    best.features_, best.cat_levels_ = list(features), levels
    log.info("lightgbm fitted: valid AUC %.3f, %d trees", best_auc, best.best_iteration_)
    return best


def predict_pd(model: lgb.LGBMClassifier, df: pd.DataFrame) -> np.ndarray:
    """Probability of default for ``df``."""
    return model.predict_proba(model_frame(df, model.features_, model.cat_levels_))[:, 1]


def shap_summary(
    model: lgb.LGBMClassifier, df: pd.DataFrame, max_rows: int = 5000, seed: int = 42
) -> pd.DataFrame:
    """Mean absolute SHAP value per feature on a fixed-seed sample of ``df``."""
    sample = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    x = model_frame(sample, model.features_, model.cat_levels_)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        values = shap.TreeExplainer(model).shap_values(x)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    out = pd.DataFrame({"feature": model.features_, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
