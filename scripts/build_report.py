"""``make report``: render the validation report and the executive memo from reports/metrics.json."""

from __future__ import annotations

from scripts._common import reports_dir, setup
from src.metrics_io import load_metrics
from src.report import render_executive_memo, render_validation_report
from src.utils import get_logger

log = get_logger("report")


def main() -> None:
    _, work = setup()
    rep = reports_dir(work)
    metrics = load_metrics(work)
    log.info("wrote %s", render_validation_report(metrics, rep / "model_validation_report.md"))
    log.info("wrote %s", render_executive_memo(metrics, rep / "executive_memo.md"))


if __name__ == "__main__":
    main()
