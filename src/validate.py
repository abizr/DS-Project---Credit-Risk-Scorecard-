"""Model validation metrics: discrimination, calibration, stability (PSI), backtest, benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

GRADE_RISK = {g: i for i, g in enumerate("ABCDEFG", start=1)}  # A = lowest risk
PSI_FLOOR = 1e-4  # proportion floor so that empty bins give a finite PSI


def discrimination_metrics(y, p) -> dict[str, float]:
    """AUC, Gini (2*AUC-1) and KS (max separation of the cumulative good/bad score distributions)."""
    y = np.asarray(y)
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr))}


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Predicted PD vs observed bad rate in equal-count bins of the predicted PD."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop") + 1
    out = df.groupby("bin").agg(n=("y", "size"), mean_pd=("p", "mean"), bad_rate=("y", "mean"))
    return out.reset_index()[["bin", "n", "mean_pd", "bad_rate"]]


def _shares(expected: pd.Series, actual: pd.Series, bins: int) -> tuple[np.ndarray, np.ndarray]:
    if pd.api.types.is_numeric_dtype(expected):
        edges = np.unique(np.nanquantile(expected.dropna(), np.linspace(0, 1, bins + 1)[1:-1]))

        def assign(s: pd.Series) -> np.ndarray:
            idx = np.digitize(s.to_numpy(dtype=float), edges)
            return np.where(s.isna().to_numpy(), len(edges) + 1, idx)

        k = len(edges) + 2
        e = np.bincount(assign(expected), minlength=k)
        a = np.bincount(assign(actual), minlength=k)
    else:
        e_s, a_s = expected.astype(object).fillna("__missing__"), actual.astype(object).fillna("__missing__")
        cats = sorted(set(e_s) | set(a_s))
        e = e_s.value_counts().reindex(cats, fill_value=0).to_numpy()
        a = a_s.value_counts().reindex(cats, fill_value=0).to_numpy()
    return e / e.sum(), a / a.sum()


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. Bins come from ``expected`` (the training baseline) only."""
    e, a = _shares(expected, actual, bins)
    e, a = np.clip(e, PSI_FLOOR, None), np.clip(a, PSI_FLOOR, None)
    return float(np.sum((a - e) * np.log(a / e)))


def backtest_by_year(
    df: pd.DataFrame, pd_col: str, year_col: str = "issue_year", target: str = "bad"
) -> pd.DataFrame:
    """Predicted PD vs actual bad rate per issue year (vintage)."""
    out = df.groupby(year_col).agg(
        n=(target, "size"), predicted_pd=(pd_col, "mean"), actual_bad_rate=(target, "mean")
    )
    return out.reset_index().rename(columns={year_col: "year"})


def benchmark_vs_grade(df: pd.DataFrame, pd_col: str, target: str = "bad") -> dict[str, float]:
    """AUC of the model vs AUC of Lending Club's own grade (A = best) on the same loans."""
    sub = df[df["grade"].isin(GRADE_RISK)]
    return {
        "auc_model": float(roc_auc_score(sub[target], sub[pd_col])),
        "auc_grade": float(roc_auc_score(sub[target], sub["grade"].map(GRADE_RISK))),
    }
