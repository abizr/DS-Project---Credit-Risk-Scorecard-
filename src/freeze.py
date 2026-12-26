"""Freeze the model before the out-of-time test set is touched."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

from src.config import REPO_ROOT

CUTOFF_METHOD = (
    "lowest cutoff on validation whose approved bad rate is at most "
    "strategy.target_bad_rate_ratio times the validation bad rate"
)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit(repo: Path = REPO_ROOT) -> str:
    """HEAD commit hash, or ``unknown`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def freeze(work_dir: Path, extra: dict | None = None, git_commit: str | None = None) -> Path:
    """Write ``reports/frozen_config.json`` once every leakage gate has passed.

    Raises:
        FileNotFoundError: If ``reports/leakage_checks.json`` is missing.
        RuntimeError: If any recorded gate failed.
    """
    work = Path(work_dir)
    checks_file = work / "reports" / "leakage_checks.json"
    if not checks_file.is_file():
        raise FileNotFoundError(f"{checks_file} not found: run `make leakage` first.")
    failed = [r["name"] for r in json.loads(checks_file.read_text())["results"] if not r["passed"]]
    if failed:
        raise RuntimeError(f"Cannot freeze: failed leakage gates: {failed}")
    artifacts = json.loads((work / "models" / "train_artifacts.json").read_text())
    files = list(artifacts.get("files", []))
    if (work / "reports" / "scorecard_points.csv").is_file():
        files.append("reports/scorecard_points.csv")
    payload = {
        "git_commit": git_commit or current_git_commit(),
        "frozen_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "features": artifacts.get("features"),
        "lgbm_params": artifacts.get("lgbm_params"),
        "files_sha256": {f: sha256_file(work / f) for f in files},
        "cutoff_method": CUTOFF_METHOD,
        **(extra or {}),
    }
    out = work / "reports" / "frozen_config.json"
    out.write_text(json.dumps(payload, indent=2))
    return out
