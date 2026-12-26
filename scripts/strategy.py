"""``make monitor`` (part 2): cut-off curve, expected loss and risk bands on the out-of-time test."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts._common import processed_dir, reports_dir, setup
from src import plots
from src.metrics_io import update_metrics
from src.strategy import cutoff_curve, financial_impact, risk_bands


def main() -> None:
    cfg, work = setup()
    rep = reports_dir(work)
    frozen = json.loads((rep / "frozen_config.json").read_text())
    pred = pd.read_parquet(processed_dir(work) / "predictions.parquet")
    test = pred[pred["split"] == "test"]
    cutoff, lgd = frozen["cutoff_score"], frozen["lgd"]
    grid = np.arange(np.floor(pred["score"].min() / 5) * 5, np.ceil(pred["score"].max() / 5) * 5 + 1, 5)
    curve = cutoff_curve(test, "score", "bad", grid)
    valid_curve = cutoff_curve(pred[pred["split"] == "valid"], "score", "bad", grid)
    at = financial_impact(test, "score", "pd_scorecard", [cutoff], lgd).iloc[0]
    approved_bad = float(cutoff_curve(test, "score", "bad", [cutoff]).iloc[0]["bad_rate_approved"])
    bands = risk_bands(test, "score", cfg["strategy"]["n_bands"], edges=frozen["band_edges"]).dropna(
        subset=["bad_rate"]
    )
    update_metrics(
        work,
        "strategy",
        {
            "lgd": lgd,
            "cutoff": cutoff,
            "approval_rate": float(at["approval_rate"]),
            "bad_rate_approved": approved_bad,
            "base_bad_rate": float(test["bad"].mean()),
            "expected_loss_rate": float(at["expected_loss_rate"]),
            "actual_loss_rate": float(at["actual_loss_rate"]),
            "n_bands": int(cfg["strategy"]["n_bands"]),
        },
    )
    update_metrics(
        work,
        "tables",
        {"cutoff_curve_valid": valid_curve, "financial_impact_test": pd.DataFrame([at]), "bands_test": bands},
        merge=True,
    )
    curve.to_csv(rep / "cutoff_curve_test.csv", index=False)
    plots.plot_cutoff_curve(
        curve,
        cutoff,
        f"Cut-off {cutoff:.0f}: approve {at['approval_rate']:.0%} of applicants",
        rep / "figures" / "cutoff_curve.png",
    )
    plots.plot_band_bad_rate(
        bands, "Bad rate falls steadily from band 1 to band 5", rep / "figures" / "band_bad_rate.png"
    )


if __name__ == "__main__":
    main()
