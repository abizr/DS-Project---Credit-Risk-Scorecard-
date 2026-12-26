"""Model monitoring: PSI per feature and score by period, performance by period, retrain rule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.validate import discrimination_metrics, psi


def retrain_status(psi_value: float, watch: float = 0.10, retrain: float = 0.25) -> str:
    """``stable`` below ``watch``, ``watch`` up to and including ``retrain``, otherwise ``retrain``."""
    if psi_value < watch:
        return "stable"
    return "watch" if psi_value <= retrain else "retrain"


def quarter_label(dates: pd.Series) -> pd.Series:
    """``2014-05-03`` -> ``2014Q2``."""
    d = pd.to_datetime(dates)
    return d.dt.year.astype(str) + "Q" + d.dt.quarter.astype(str)


def psi_report(
    df: pd.DataFrame,
    features: list[str],
    period_col: str,
    baseline_period: str,
    watch: float = 0.10,
    retrain: float = 0.25,
) -> pd.DataFrame:
    """PSI of every feature (or score column) in every period against the baseline period.

    The baseline bins come from the baseline period only (train), so later periods never shape them.
    """
    base = df[df[period_col] == baseline_period]
    rows = []
    for period, part in df.groupby(period_col, sort=True):
        for f in features:
            value = psi(base[f], part[f])
            rows.append(
                {
                    "feature": f,
                    "period": period,
                    "psi": value,
                    "status": retrain_status(value, watch, retrain),
                }
            )
    return pd.DataFrame(rows, columns=["feature", "period", "psi", "status"])


def performance_by_period(df: pd.DataFrame, pd_col: str, target: str, period_col: str) -> pd.DataFrame:
    """Observations, AUC and KS per period (NaN when a period has a single class)."""
    rows = []
    for period, part in df.groupby(period_col, sort=True):
        if part[target].nunique() < 2:
            auc = ks = np.nan
        else:
            m = discrimination_metrics(part[target], part[pd_col])
            auc, ks = m["auc"], m["ks"]
        rows.append({"period": period, "n": int(len(part)), "auc": auc, "ks": ks})
    return pd.DataFrame(rows, columns=["period", "n", "auc", "ks"])
