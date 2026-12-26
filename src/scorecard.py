"""WoE scorecard (champion model): optimal binning, IV selection, logistic regression, points.

Everything data dependent (bin edges, WoE, IV, correlation filter, coefficients, category sets,
medians) is learned from the frame passed to :func:`fit_scorecard`, i.e. the training split only.
Scoring other frames never changes the fitted state.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression

from src.leakage import assert_allowed_features
from src.utils import get_logger

log = get_logger(__name__)


def odds_to_score(odds, base_score: float = 600, base_odds: float = 50, pdo: float = 20):
    """Map good:bad odds to a score: ``base_score`` at ``base_odds``, +``pdo`` per doubling."""
    factor = pdo / math.log(2)
    return base_score + factor * (np.log(odds) - math.log(base_odds))


def _is_categorical(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)


def compute_train_stats(
    df: pd.DataFrame, features: list[str], categorical: list[str], target: str = "bad"
) -> dict:
    """Statistics learned from the fitting frame (also recomputed by gate L3 to prove train-only fitting)."""
    return {
        "n_rows": int(len(df)),
        "bad_rate": float(df[target].mean()),
        "numeric_medians": {f: float(df[f].median()) for f in features if f not in categorical},
        "categories": {f: sorted(df[f].dropna().astype(str).unique()) for f in categorical},
    }


class Scorecard:
    """Fitted scorecard. Build it with :func:`fit_scorecard`."""

    def __init__(self, **state):
        self.__dict__.update(state)

    # ------------------------------------------------------------------ helpers
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select model columns; unseen categories become missing (own WoE bin)."""
        x = df[self.input_features_].copy()
        for col in self.categorical_:
            seen = set(self.train_stats_["categories"][col])
            x[col] = x[col].astype(object).where(x[col].isin(seen), np.nan)
        for col in x.columns.difference(self.categorical_):
            x[col] = pd.to_numeric(x[col], errors="coerce")
        return x

    def transform_woe(self, df: pd.DataFrame) -> pd.DataFrame:
        """WoE values of the final features (missing values use the empirical WoE of the Missing bin)."""
        woe = self.binning_process_.transform(self._prepare(df), metric="woe", metric_missing="empirical")
        woe = pd.DataFrame(np.asarray(woe), columns=self.selected_by_iv_, index=df.index)
        return woe[self.features_].fillna(0.0)

    # --------------------------------------------------------------- prediction
    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of default (``bad`` = 1)."""
        return self.model_.predict_proba(self.transform_woe(df).to_numpy())[:, 1]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Scorecard points; higher means lower risk."""
        logit = self.model_.decision_function(self.transform_woe(df).to_numpy())
        return self.offset_ - self.factor_ * logit

    def points_table(self) -> pd.DataFrame:
        """One row per feature bin (``feature, bin, woe, points``) plus an intercept row."""
        rows = [
            {
                "feature": "(intercept)",
                "bin": "",
                "woe": np.nan,
                "points": self.offset_ - self.factor_ * float(self.model_.intercept_[0]),
            }
        ]
        for feat, coef in zip(self.features_, self.coef_, strict=True):
            table = self.binning_process_.get_binned_variable(feat).binning_table.build()
            table = table[~table.index.astype(str).isin(["Totals"]) & table["Bin"].notna()]
            for _, r in table.iterrows():
                woe = 0.0 if pd.isna(r["WoE"]) else float(r["WoE"])
                rows.append(
                    {"feature": feat, "bin": str(r["Bin"]), "woe": woe, "points": -self.factor_ * coef * woe}
                )
        return pd.DataFrame(rows, columns=["feature", "bin", "woe", "points"])


def fit_scorecard(
    train: pd.DataFrame,
    features: list[str],
    target: str = "bad",
    base_score: int = 600,
    base_odds: float = 50.0,
    pdo: int = 20,
    iv_min: float = 0.02,
    corr_max: float = 0.70,
) -> Scorecard:
    """Fit the champion scorecard on the training split.

    Steps: drop constant features, optimal binning with IV >= ``iv_min``, drop the lower-IV member of
    every pair with |WoE correlation| > ``corr_max``, logistic regression on WoE, scale to points.

    Raises:
        ValueError: If a feature is not on the allowlist.
    """
    assert_allowed_features(features)
    x_all = train[features]
    usable = [f for f in features if x_all[f].nunique(dropna=True) >= 2]
    dropped = sorted(set(features) - set(usable))
    if dropped:
        log.info("dropped constant features: %s", dropped)
    categorical = [f for f in usable if _is_categorical(train[f])]
    stats = compute_train_stats(train, usable, categorical, target)
    card = Scorecard(
        input_features_=usable,
        categorical_=categorical,
        train_stats_=stats,
        base_score=base_score,
        base_odds=base_odds,
        pdo=pdo,
    )
    x = card._prepare(train)
    y = train[target].to_numpy()
    bp = BinningProcess(
        variable_names=usable,
        categorical_variables=categorical or None,
        selection_criteria={"iv": {"min": iv_min}},
        min_prebin_size=0.02,
    )
    bp.fit(x, y)
    summary = bp.summary()
    card.selected_by_iv_ = [f for f in usable if bool(summary.set_index("name").loc[f, "selected"])]
    card.binning_process_ = bp
    iv = summary.set_index("name")["iv"]
    card.iv_table_ = (
        pd.DataFrame({"feature": usable, "iv": [float(iv[f]) for f in usable]})
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )
    if not card.selected_by_iv_:
        raise ValueError(f"no feature passes the IV threshold of {iv_min}")
    card.features_ = card.selected_by_iv_
    woe = card.transform_woe(train)
    kept: list[str] = []
    for feat in sorted(card.selected_by_iv_, key=lambda f: -float(iv[f])):
        if all(abs(woe[feat].corr(woe[k])) <= corr_max for k in kept):
            kept.append(feat)
    card.features_ = [f for f in card.selected_by_iv_ if f in kept]
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(card.transform_woe(train).to_numpy(), y)
    card.model_, card.coef_ = model, model.coef_[0]
    card.factor_ = pdo / math.log(2)
    card.offset_ = base_score - card.factor_ * math.log(base_odds)
    log.info("scorecard fitted: %d features", len(card.features_))
    return card
