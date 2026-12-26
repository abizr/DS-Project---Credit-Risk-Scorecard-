"""Charts for the reports: one style, fixed colours (champion vs challenger never swap)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

CHAMPION, CHALLENGER, BAD, GOOD, GREY = "#1F4E79", "#D98C1F", "#B03A2E", "#2E7D6B", "#7F8C8D"
SERIES = [CHAMPION, CHALLENGER, GREY]


def apply_style() -> None:
    """Apply the shared chart style (colour-blind safe palette, light grid, left-aligned titles)."""
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "font.size": 10,
            "figure.figsize": (7.5, 4.5),
            "legend.frameon": False,
            "savefig.dpi": 200,
        }
    )


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc(curves: dict[str, tuple], title: str, path: Path) -> Path:
    """ROC curves; ``curves`` maps a label to ``(y_true, score)``."""
    apply_style()
    fig, ax = plt.subplots()
    for (name, (y, p)), color in zip(curves.items(), SERIES, strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1)
    ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_ks(y, p, title: str, path: Path) -> Path:
    """Cumulative distribution of the predicted PD for good and bad loans, with the KS gap marked."""
    apply_style()
    y, p = np.asarray(y), np.asarray(p)
    grid = np.sort(np.unique(p))
    cdf_bad = np.searchsorted(np.sort(p[y == 1]), grid, side="right") / max((y == 1).sum(), 1)
    cdf_good = np.searchsorted(np.sort(p[y == 0]), grid, side="right") / max((y == 0).sum(), 1)
    k = int(np.argmax(np.abs(cdf_bad - cdf_good)))
    fig, ax = plt.subplots()
    ax.plot(grid, cdf_good, color=GOOD, label="Good loans")
    ax.plot(grid, cdf_bad, color=BAD, label="Bad loans")
    ax.vlines(grid[k], cdf_bad[k], cdf_good[k], color="black", linestyle=":")
    ax.annotate(
        f"KS = {abs(cdf_bad[k] - cdf_good[k]):.3f}",
        (grid[k], (cdf_bad[k] + cdf_good[k]) / 2),
        xytext=(8, 0),
        textcoords="offset points",
    )
    ax.set(title=title, xlabel="Predicted probability of default", ylabel="Cumulative share of loans")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_score_distribution(score: pd.Series, y: pd.Series, title: str, path: Path) -> Path:
    """Score histogram for good and bad loans."""
    apply_style()
    fig, ax = plt.subplots()
    bins = np.linspace(score.min(), score.max(), 40)
    ax.hist(score[y == 0], bins=bins, alpha=0.6, color=GOOD, label="Good loans", density=True)
    ax.hist(score[y == 1], bins=bins, alpha=0.6, color=BAD, label="Bad loans", density=True)
    ax.set(title=title, xlabel="Scorecard points (higher = lower risk)", ylabel="Density")
    ax.legend()
    return _save(fig, path)


def plot_calibration(cal: pd.DataFrame, title: str, path: Path) -> Path:
    """Predicted PD vs observed bad rate per bin."""
    apply_style()
    fig, ax = plt.subplots()
    top = float(max(cal["mean_pd"].max(), cal["bad_rate"].max())) * 1.05
    ax.plot([0, top], [0, top], color=GREY, linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(cal["mean_pd"], cal["bad_rate"], marker="o", color=CHAMPION, label="Scorecard")
    ax.set(title=title, xlabel="Mean predicted PD", ylabel="Observed bad rate")
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_psi(psi: pd.DataFrame, watch: float, retrain: float, title: str, path: Path, top: int = 8) -> Path:
    """PSI by period for the features with the largest drift; threshold lines at ``watch`` and ``retrain``."""
    apply_style()
    fig, ax = plt.subplots()
    order = psi.groupby("feature")["psi"].max().sort_values(ascending=False).index[:top]
    for feat in order:
        part = psi[psi["feature"] == feat]
        ax.plot(part["period"], part["psi"], marker="o", linewidth=1.2, label=feat)
    ax.axhline(watch, color=CHALLENGER, linestyle="--", linewidth=1)
    ax.axhline(retrain, color=BAD, linestyle="--", linewidth=1)
    ax.annotate(f"watch {watch:.2f}", (0, watch), xytext=(2, 3), textcoords="offset points", color=CHALLENGER)
    ax.annotate(f"retrain {retrain:.2f}", (0, retrain), xytext=(2, 3), textcoords="offset points", color=BAD)
    ax.set(title=title, xlabel="Issue quarter", ylabel="PSI vs training")
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, path)


def plot_performance_trend(perf: pd.DataFrame, title: str, path: Path) -> Path:
    """AUC and KS per issue quarter."""
    apply_style()
    fig, ax = plt.subplots()
    ax.plot(perf["period"], perf["auc"], marker="o", color=CHAMPION, label="AUC")
    ax.plot(perf["period"], perf["ks"], marker="s", color=CHALLENGER, label="KS")
    ax.set(title=title, xlabel="Issue quarter", ylabel="Metric value")
    ax.legend()
    return _save(fig, path)


def plot_cutoff_curve(curve: pd.DataFrame, chosen: float | None, title: str, path: Path) -> Path:
    """Approval rate and approved bad rate by cut-off; the recommended cut-off is marked."""
    apply_style()
    fig, ax = plt.subplots()
    ax.plot(curve["cutoff"], curve["approval_rate"], color=CHAMPION, label="Approval rate")
    ax.set(title=title, xlabel="Score cut-off", ylabel="Approval rate")
    ax2 = ax.twinx()
    ax2.plot(curve["cutoff"], curve["bad_rate_approved"], color=BAD, label="Bad rate (approved)")
    ax2.set_ylabel("Bad rate among approved")
    ax2.grid(False)
    if chosen is not None:
        ax.axvline(chosen, color="black", linestyle=":")
        ax.annotate(
            f"cut-off {chosen:.0f}", (chosen, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points"
        )
    fig.legend(
        *[
            sum(z, [])
            for z in zip(ax.get_legend_handles_labels(), ax2.get_legend_handles_labels(), strict=True)
        ],
        loc="lower left",
        bbox_to_anchor=(0.12, 0.12),
    )
    return _save(fig, path)


def plot_band_bad_rate(bands: pd.DataFrame, title: str, path: Path) -> Path:
    """Observed bad rate per risk band (band 1 = riskiest)."""
    apply_style()
    fig, ax = plt.subplots()
    bars = ax.bar(bands["band"].astype(str), bands["bad_rate"], color=CHAMPION)
    for b, v in zip(bars, bands["bad_rate"], strict=True):
        ax.annotate(
            f"{v:.1%}",
            (b.get_x() + b.get_width() / 2, v),
            ha="center",
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set(title=title, xlabel="Risk band (1 = riskiest)", ylabel="Bad rate")
    return _save(fig, path)


def plot_shap(shap_df: pd.DataFrame, title: str, path: Path, top: int = 15) -> Path:
    """Mean absolute SHAP value of the challenger."""
    apply_style()
    d = shap_df.sort_values("mean_abs_shap").tail(top)
    fig, ax = plt.subplots()
    ax.barh(d["feature"], d["mean_abs_shap"], color=CHALLENGER)
    ax.set(title=title, xlabel="Mean |SHAP value|")
    return _save(fig, path)


def plot_scorecard_points(points: pd.DataFrame, title: str, path: Path, top: int = 12) -> Path:
    """Points range (max minus min over bins) per feature: how much each variable moves the score."""
    apply_style()
    t = points[points["feature"] != "(intercept)"]
    rng = (
        (t.groupby("feature")["points"].max() - t.groupby("feature")["points"].min()).sort_values().tail(top)
    )
    fig, ax = plt.subplots()
    ax.barh(rng.index, rng.values, color=CHAMPION)
    ax.set(title=title, xlabel="Points range across bins")
    return _save(fig, path)
