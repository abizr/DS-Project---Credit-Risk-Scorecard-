"""Automated data-leakage gates L1-L10 (thresholds come from ``config.yaml``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from src.challenger import model_frame
from src.leakage import assert_allowed_features
from src.scorecard import compute_train_stats

SPLIT_ORDER = ("train", "valid", "test")


@dataclass
class CheckResult:
    """Outcome of one gate: pass flag, the measured value, the rule and a readable explanation."""

    name: str
    passed: bool
    value: float | None
    threshold: str
    detail: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["value"] = None if d["value"] is None else float(d["value"])
        return d


def check_allowlist(features: list[str]) -> CheckResult:
    """L1: every model feature is on the allowlist."""
    try:
        assert_allowed_features(features)
    except ValueError as err:
        return CheckResult("L1 allowlist", False, None, "all features allowed", str(err))
    return CheckResult(
        "L1 allowlist", True, float(len(features)), "all features allowed", f"{len(features)} features"
    )


def check_split_integrity(
    splits: dict[str, pd.DataFrame],
    date_col: str = "issue_d",
    id_col: str = "id",
    target: str = "bad",
    min_bads: int = 5000,
) -> CheckResult:
    """L2: chronological order, no shared ids, enough bad loans in each split present."""
    names = [k for k in SPLIT_ORDER if k in splits]
    problems = []
    for a, b in zip(names[:-1], names[1:], strict=True):
        if pd.to_datetime(splits[a][date_col]).max() >= pd.to_datetime(splits[b][date_col]).min():
            problems.append(f"{a} overlaps or follows {b} in time")
        shared = len(set(splits[a][id_col]) & set(splits[b][id_col]))
        if shared:
            problems.append(f"{shared} id values shared between {a} and {b}")
    bads = {k: int(splits[k][target].sum()) for k in names}
    problems += [f"{k} has {v} bad loans (< {min_bads})" for k, v in bads.items() if v < min_bads]
    return CheckResult(
        "L2 split integrity",
        not problems,
        float(min(bads.values())),
        f"ordered, disjoint, >= {min_bads} bads per split",
        "; ".join(problems) or f"bads per split: {bads}",
    )


def check_train_only_fitting(
    card, train: pd.DataFrame, valid: pd.DataFrame, target: str = "bad"
) -> CheckResult:
    """L3: stored statistics equal those recomputed from train; scoring valid leaves the model unchanged."""
    fresh = compute_train_stats(train, card.input_features_, card.categorical_, target)
    problems = []
    if card.train_stats_["n_rows"] != fresh["n_rows"]:
        problems.append(f"n_rows: fitted on {card.train_stats_['n_rows']} rows vs train {fresh['n_rows']}")
    if not np.isclose(card.train_stats_["bad_rate"], fresh["bad_rate"]):
        problems.append("bad_rate differs from train")
    if not np.allclose(
        list(card.train_stats_["numeric_medians"].values()),
        list(fresh["numeric_medians"].values()),
        equal_nan=True,
    ):
        problems.append("numeric medians differ from train")
    if card.train_stats_["categories"] != fresh["categories"]:
        problems.append("category sets differ from train")
    before = card.points_table().copy()
    card.score(valid)
    if not before.equals(card.points_table()):
        problems.append("scoring validation data changed the fitted state")
    return CheckResult(
        "L3 fit on train only", not problems, None, "stored stats == train stats", "; ".join(problems) or "ok"
    )


def label_shuffle_auc(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
    fit_predict: Callable,
    seed: int = 42,
    target: str = "bad",
    max_rows: int | None = None,
) -> float:
    """L4 helper: refit with permuted train labels and return the AUC on the real validation labels."""
    tr = train if not max_rows or len(train) <= max_rows else train.sample(max_rows, random_state=seed)
    shuffled = tr.copy()
    shuffled[target] = np.random.default_rng(seed).permutation(tr[target].to_numpy())
    return float(roc_auc_score(valid[target], fit_predict(shuffled, valid, features)))


def check_label_shuffle(aucs: dict[str, float], band: list[float]) -> CheckResult:
    """L4: shuffled-label models must score at chance level on validation."""
    lo, hi = band
    off = {k: round(v, 3) for k, v in aucs.items() if not lo <= v <= hi}
    return CheckResult(
        "L4 label shuffle",
        not off,
        float(max(aucs.values(), key=lambda v: abs(v - 0.5))),
        f"AUC in [{lo}, {hi}]",
        f"outside band: {off}" if off else f"AUCs { ({k: round(v, 3) for k, v in aucs.items()}) }",
    )


def _oriented_auc(y: pd.Series, x: np.ndarray) -> float:
    if len(np.unique(x)) < 2 or y.nunique() < 2:
        return 0.5
    auc = roc_auc_score(y, x)
    return float(0.5 + abs(auc - 0.5))


def single_feature_auc(
    train: pd.DataFrame, valid: pd.DataFrame, features: list[str], target: str = "bad"
) -> pd.DataFrame:
    """L5 helper: orientation-free univariate AUC per feature on train and valid (train-only encodings)."""
    rows = []
    for f in features:
        if pd.api.types.is_numeric_dtype(train[f]):
            fill = train[f].median()
            xt, xv = train[f].fillna(fill).to_numpy(), valid[f].fillna(fill).to_numpy()
        else:
            rate = train.groupby(train[f].astype(object).fillna("__missing__"))[target].mean()
            default = train[target].mean()
            xt = train[f].astype(object).fillna("__missing__").map(rate).fillna(default).to_numpy()
            xv = valid[f].astype(object).fillna("__missing__").map(rate).fillna(default).to_numpy()
        rows.append(
            {
                "feature": f,
                "auc_train": _oriented_auc(train[target], xt),
                "auc_valid": _oriented_auc(valid[target], xv),
            }
        )
    return pd.DataFrame(rows)


def check_single_feature_auc(table: pd.DataFrame, max_auc: float) -> CheckResult:
    """L5: no single feature may separate good from bad suspiciously well."""
    hot = table[(table["auc_train"] > max_auc) | (table["auc_valid"] > max_auc)]
    detail = "; ".join(
        f"{r.feature}: train {r.auc_train:.3f}, valid {r.auc_valid:.3f}" for r in hot.itertuples()
    )
    return CheckResult(
        "L5 single-feature AUC",
        hot.empty,
        float(table[["auc_train", "auc_valid"]].to_numpy().max()),
        f"<= {max_auc}",
        detail or "no feature above the limit",
    )


def feature_int_rate_relation(
    train: pd.DataFrame, valid: pd.DataFrame, features: list[str], seed: int = 42
) -> dict:
    """L6 helper: correlation of features with ``int_rate`` and R2 of predicting ``int_rate`` from all features."""
    numeric = [f for f in features if pd.api.types.is_numeric_dtype(train[f])]
    corr = pd.DataFrame(
        {"feature": numeric, "abs_corr": [abs(train[f].corr(train["int_rate"])) for f in numeric]}
    )
    corr = corr.fillna(0.0).sort_values("abs_corr", ascending=False).reset_index(drop=True)
    levels = {f: sorted(train[f].dropna().astype(str).unique()) for f in features if f not in numeric}
    model = lgb.LGBMRegressor(
        n_estimators=200,
        num_leaves=15,
        learning_rate=0.1,
        random_state=seed,
        verbose=-1,
        deterministic=True,
        force_row_wise=True,
    )
    model.fit(model_frame(train, features, levels), train["int_rate"])
    r2 = float(r2_score(valid["int_rate"], model.predict(model_frame(valid, features, levels))))
    top = corr.iloc[0] if len(corr) else None
    return {
        "max_abs_corr": float(top["abs_corr"]) if top is not None else 0.0,
        "max_corr_feature": str(top["feature"]) if top is not None else "",
        "r2": r2,
        "corr_table": corr,
    }


def check_int_rate_proxy(rel: dict, corr_max: float, r2_max: float) -> CheckResult:
    """L6: features must not rebuild Lending Club's own interest rate."""
    problems = []
    if rel["max_abs_corr"] > corr_max:
        problems.append(f"{rel['max_corr_feature']} correlates {rel['max_abs_corr']:.3f} with int_rate")
    if rel["r2"] > r2_max:
        problems.append(f"int_rate predictable from features, R2 {rel['r2']:.3f}")
    return CheckResult(
        "L6 int_rate proxy",
        not problems,
        rel["r2"],
        f"|corr| <= {corr_max}, R2 <= {r2_max}",
        "; ".join(problems) or f"max |corr| {rel['max_abs_corr']:.3f}, R2 {rel['r2']:.3f}",
    )


def monthly_missing_rate(
    df: pd.DataFrame, features: list[str], date_col: str = "issue_d", min_rows: int = 200
) -> pd.DataFrame:
    """L7 helper: share of missing values per feature and issue month (thin months are dropped)."""
    month = pd.to_datetime(df[date_col]).dt.to_period("M")
    counts = df.groupby(month).size()
    table = df[features].isna().groupby(month).mean()
    return table.loc[counts[counts >= min_rows].index]


def check_monthly_availability(table: pd.DataFrame, jump_pp: float) -> CheckResult:
    """L7: a feature whose missing rate jumps between months changes meaning over time."""
    jumps = (table.diff().abs().max() * 100).dropna()
    hot = jumps[jumps >= jump_pp]
    return CheckResult(
        "L7 monthly availability",
        hot.empty,
        float(jumps.max()) if len(jumps) else 0.0,
        f"jump < {jump_pp} pp",
        "; ".join(f"{k}: {v:.0f} pp" for k, v in hot.items()) or "stable availability",
    )


def generalization_gap(
    auc_train: float,
    auc_valid: float,
    auc_test: float | None = None,
    train_valid_max: float = 0.05,
    valid_test_max: float = 0.03,
) -> CheckResult:
    """L8: overfitting and out-of-time decay."""
    problems = []
    if auc_train - auc_valid > train_valid_max:
        problems.append(f"train-valid gap {auc_train - auc_valid:.3f} > {train_valid_max}")
    if auc_test is None:
        note = "valid-test not evaluated yet"
    else:
        note = f"valid-test gap {auc_valid - auc_test:.3f}"
        if auc_valid - auc_test > valid_test_max:
            problems.append(f"valid-test gap {auc_valid - auc_test:.3f} > {valid_test_max}")
    return CheckResult(
        "L8 generalization gap",
        not problems,
        auc_train - auc_valid,
        f"train-valid <= {train_valid_max}, valid-test <= {valid_test_max}",
        "; ".join(problems) or f"train-valid gap {auc_train - auc_valid:.3f}; {note}",
    )


def attribution_concentration(
    shap_df: pd.DataFrame, iv_table: pd.DataFrame, shap_top_max: float = 0.40, iv_max: float = 0.50
) -> CheckResult:
    """L9: one feature must not dominate SHAP, and no IV may look too good to be true."""
    share = float(shap_df["mean_abs_shap"].max() / shap_df["mean_abs_shap"].sum())
    top = str(shap_df.sort_values("mean_abs_shap").iloc[-1]["feature"])
    iv_top = iv_table.sort_values("iv").iloc[-1]
    problems = []
    if share > shap_top_max:
        problems.append(f"{top} carries {share:.0%} of SHAP")
    if iv_top["iv"] > iv_max:
        problems.append(f"{iv_top['feature']} has IV {iv_top['iv']:.2f}")
    return CheckResult(
        "L9 attribution concentration",
        not problems,
        share,
        f"SHAP share <= {shap_top_max}, IV <= {iv_max}",
        "; ".join(problems) or f"top SHAP share {share:.0%} ({top}), max IV {iv_top['iv']:.2f}",
    )


def plausibility(aucs: dict[str, float], max_auc: float = 0.72) -> CheckResult:
    """L10: an AUC above the limit is treated as leakage until proven otherwise."""
    hot = {k: round(v, 3) for k, v in aucs.items() if v > max_auc}
    return CheckResult(
        "L10 plausibility",
        not hot,
        float(max(aucs.values())),
        f"AUC <= {max_auc}",
        f"above limit: {hot}" if hot else f"AUCs { ({k: round(v, 3) for k, v in aucs.items()}) }",
    )
