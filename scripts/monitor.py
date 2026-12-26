"""``make monitor`` (part 1): PSI of the score and the scorecard variables, AUC and KS per issue quarter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._common import load_artifacts, load_features, processed_dir, reports_dir, setup
from src import plots
from src.metrics_io import update_metrics
from src.monitor import performance_by_period, psi_report, quarter_label, retrain_status


def main() -> None:
    cfg, work = setup()
    mon, rep = cfg["monitoring"], reports_dir(work)
    pred = pd.read_parquet(processed_dir(work) / "predictions.parquet")
    df = load_features(work, include_test=True).merge(pred[["id", "split", "score", "pd_scorecard"]], on="id")
    df["period"] = np.where(df["split"] == "train", "train", quarter_label(df["issue_d"]))
    feats = load_artifacts(work)["scorecard_features"] + ["score"]
    report = psi_report(df, feats, "period", "train", mon["psi_watch"], mon["psi_retrain"])
    report.to_csv(rep / "psi_report.csv", index=False)
    perf = performance_by_period(df[df["split"] != "train"], "pd_scorecard", "bad", "period")
    perf.to_csv(rep / "performance_by_quarter.csv", index=False)
    later = report[report["period"] != "train"]
    score_psi = later[later["feature"] == "score"].reset_index(drop=True)
    worst = float(score_psi["psi"].max())
    update_metrics(
        work,
        "monitoring",
        {
            "score_psi_max": worst,
            "score_psi_status": retrain_status(worst, mon["psi_watch"], mon["psi_retrain"]),
            "features_to_retrain": sorted(
                later.loc[later["status"] == "retrain", "feature"].unique().tolist()
            ),
            "latest_period": str(perf["period"].iloc[-1]),
        },
    )
    update_metrics(
        work,
        "tables",
        {"psi_score_by_period": score_psi[["period", "psi", "status"]], "performance_by_quarter": perf},
        merge=True,
    )
    later_plot = later.copy()
    plots.plot_psi(
        later_plot,
        mon["psi_watch"],
        mon["psi_retrain"],
        f"Score PSI peaks at {worst:.3f}; variables drift more",
        rep / "figures" / "psi_by_quarter.png",
    )
    plots.plot_performance_trend(
        perf, "Ranking power by issue quarter", rep / "figures" / "performance_by_quarter.png"
    )


if __name__ == "__main__":
    main()
