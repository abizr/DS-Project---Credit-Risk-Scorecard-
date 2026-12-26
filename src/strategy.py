"""Business strategy: cut-off curve, empirical LGD, expected loss, risk bands, financial impact."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def cutoff_curve(df: pd.DataFrame, score_col: str, target: str, cutoffs: Sequence[float]) -> pd.DataFrame:
    """Approval rate and bad rate among approved loans for each score cut-off (approve if score >= cutoff)."""
    rows = []
    for c in cutoffs:
        ok = df[score_col] >= c
        rows.append(
            {
                "cutoff": float(c),
                "approval_rate": float(ok.mean()),
                "bad_rate_approved": float(df.loc[ok, target].mean()) if ok.any() else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=["cutoff", "approval_rate", "bad_rate_approved"])


def choose_cutoff(curve: pd.DataFrame, base_bad_rate: float, target_ratio: float) -> float | None:
    """Lowest cut-off (highest approval) whose approved bad rate is at most ``target_ratio * base_bad_rate``.

    Use the validation curve and validation bad rate. Returns ``None`` if no cut-off qualifies.
    """
    ok = curve[(curve["approval_rate"] > 0) & (curve["bad_rate_approved"] <= target_ratio * base_bad_rate)]
    return float(ok["cutoff"].min()) if len(ok) else None


def empirical_lgd(
    df: pd.DataFrame, target: str = "bad", ead_col: str = "funded_amnt", recoveries_col: str = "recoveries"
) -> float:
    """LGD = 1 - recoveries / funded amount over defaulted loans, clipped to [0, 1].

    Pass the training split only. Principal repaid before default is ignored, so LGD is overstated.
    """
    bad = df[df[target] == 1]
    if bad.empty:
        raise ValueError("no defaulted loans to estimate LGD")
    return float(np.clip(1 - bad[recoveries_col].sum() / bad[ead_col].sum(), 0.0, 1.0))


def expected_loss(pd_: np.ndarray, lgd: float, ead: np.ndarray) -> np.ndarray:
    """Expected loss per loan: PD x LGD x EAD."""
    return np.asarray(pd_) * lgd * np.asarray(ead)


def risk_bands(
    df: pd.DataFrame,
    score_col: str,
    n_bands: int = 5,
    edges: Sequence[float] | None = None,
    target: str = "bad",
) -> pd.DataFrame:
    """Risk bands by score; band 1 is the riskiest (lowest scores).

    Args:
        edges: Internal band edges. Pass edges derived from the training scores so that band
            definitions never depend on the data being described; default: quantiles of ``df``.
    """
    inner = np.asarray(
        edges if edges is not None else df[score_col].quantile(np.arange(1, n_bands) / n_bands)
    )
    band = np.searchsorted(inner, df[score_col].to_numpy(), side="right") + 1
    g = df.assign(band=band).groupby("band")
    out = g.agg(
        score_min=(score_col, "min"),
        score_max=(score_col, "max"),
        n=(target, "size"),
        bad_rate=(target, "mean"),
    )
    out = out.reindex(range(1, len(inner) + 2))
    out["n"] = out["n"].fillna(0).astype(int)
    return out.reset_index()[["band", "score_min", "score_max", "n", "bad_rate"]]


def financial_impact(
    df: pd.DataFrame,
    score_col: str,
    pd_col: str,
    cutoffs: Sequence[float],
    lgd: float,
    ead_col: str = "funded_amnt",
    recoveries_col: str = "recoveries",
    target: str = "bad",
) -> pd.DataFrame:
    """Exposure, expected loss and realised loss of the approved book for each cut-off."""
    rows = []
    for c in cutoffs:
        a = df[df[score_col] >= c]
        exposure = float(a[ead_col].sum())
        el = float(expected_loss(a[pd_col].to_numpy(), lgd, a[ead_col].to_numpy()).sum())
        actual = float((a[target] * (a[ead_col] - a[recoveries_col])).sum())
        rows.append(
            {
                "cutoff": float(c),
                "approval_rate": float(len(a) / len(df)),
                "approved_exposure": exposure,
                "expected_loss": el,
                "expected_loss_rate": el / exposure if exposure else np.nan,
                "actual_loss": actual,
                "actual_loss_rate": actual / exposure if exposure else np.nan,
            }
        )
    return pd.DataFrame(rows)
