"""Locate the raw data file and the working directory (local machine or Kaggle)."""

from __future__ import annotations

import os
from pathlib import Path

from src.config import REPO_ROOT, load_config

KAGGLE_INPUT = Path("/kaggle/input")
RAW_PATTERN = "accepted_2007_to_2018Q4.csv*"


def resolve_raw_csv(config: dict | None = None, kaggle_input: Path = KAGGLE_INPUT) -> Path:
    """Find the Lending Club accepted-loans file.

    Order: ``RAW_CSV`` environment variable, ``paths.raw_csv`` in the config, then the first file
    matching ``accepted_2007_to_2018Q4.csv*`` (``.gz`` included) below ``/kaggle/input``.

    Raises:
        FileNotFoundError: If none of the three locations has the file; the message names all three.
    """
    cfg = config or load_config()
    tried: list[str] = []
    env = os.environ.get("RAW_CSV")
    if env and Path(env).is_file():
        return Path(env)
    tried.append(f"RAW_CSV env var ({env or 'not set'})")
    configured = Path(cfg["paths"]["raw_csv"])
    configured = configured if configured.is_absolute() else REPO_ROOT / configured
    if configured.is_file():
        return configured
    tried.append(f"paths.raw_csv in config.yaml ({configured})")
    if kaggle_input.is_dir():
        hits = sorted(kaggle_input.rglob(RAW_PATTERN))
        if hits:
            return hits[0]
    tried.append(f"{RAW_PATTERN} under {kaggle_input}")
    raise FileNotFoundError("Raw data file not found. Tried: " + "; ".join(tried))


def resolve_work_dir(config: dict | None = None) -> Path:
    """Directory for data/, models/ and reports/ (``WORK_DIR`` or ``paths.work_dir``)."""
    cfg = config or load_config()
    raw = os.environ.get("WORK_DIR") or cfg["paths"]["work_dir"]
    path = Path(raw)
    path = path if path.is_absolute() else (REPO_ROOT / path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
