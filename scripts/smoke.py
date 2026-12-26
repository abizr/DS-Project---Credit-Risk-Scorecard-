"""End-to-end smoke test on synthetic data (``make smoke``).

Runs every pipeline stage in a temporary work directory and checks the artefacts. The synthetic
numbers prove that the plumbing works; they are not results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from src.config import REPO_ROOT
from src.synthetic import make_loans

BEFORE_FREEZE = ["build_data", "build_features", "train", "run_leakage_checks"]
AFTER_FREEZE = ["freeze", "final_evaluation", "monitor", "strategy", "build_report"]


def _run(stage: str, env: dict) -> int:
    print(f"\n=== {stage} ===", flush=True)
    return subprocess.run([sys.executable, "-m", f"scripts.{stage}"], cwd=REPO_ROOT, env=env).returncode


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="smoke_"))
    raw = work / "accepted.csv"
    make_loans(20000, seed=7).to_csv(raw, index=False)
    env = {
        **os.environ,
        "SMOKE": "1",
        "WORK_DIR": str(work),
        "RAW_CSV": str(raw),
        "PYTHONPATH": str(REPO_ROOT),
    }
    for stage in BEFORE_FREEZE:
        if _run(stage, env) != 0:
            sys.exit(f"smoke failed at {stage}")
    if _run("final_evaluation", env) == 0:
        sys.exit("smoke failed: final_evaluation ran before freeze (the test-set guard is broken)")
    print("final_evaluation refused to run before freeze, as intended")
    for stage in AFTER_FREEZE:
        if _run(stage, env) != 0:
            sys.exit(f"smoke failed at {stage}")
    metrics = json.loads((work / "reports" / "metrics.json").read_text())
    for key in ("run_metadata", "validation", "monitoring", "strategy", "leakage", "tables"):
        assert key in metrics, f"metrics.json lacks {key}"
    assert all(g["passed"] for g in metrics["leakage"]), "a leakage gate failed in the smoke run"
    assert metrics["run_metadata"]["smoke"] is True
    for name in ("model_validation_report.md", "executive_memo.md", "frozen_config.json", "test_access.log"):
        assert (work / "reports" / name).is_file(), f"missing reports/{name}"
    assert any((work / "reports" / "figures").glob("*.png")), "no figures written"
    log = (work / "reports" / "test_access.log").read_text().splitlines()
    assert log and all(
        "final_evaluation.py" in line or "monitor" in line or "strategy" in line for line in log
    )
    print(f"\nSMOKE OK ({work}); test accessed {len(log)} time(s)")


if __name__ == "__main__":
    main()
