"""Time-based train / validation / out-of-time test split with a guarded test set."""

from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.paths import resolve_work_dir

SPLITS = ("train", "valid", "test")


class FrozenConfigMissingError(RuntimeError):
    """Raised when the test set is requested before ``make freeze`` has written the freeze file."""


def time_split(
    df: pd.DataFrame, date_col: str = "issue_d", cfg: dict | None = None
) -> dict[str, pd.DataFrame]:
    """Split by calendar ranges from ``config.yaml`` (never randomly).

    Returns:
        Dict with keys ``train``, ``valid``, ``test`` (inclusive date ranges, fresh indexes).
    """
    cfg = cfg or load_config()
    dates = pd.to_datetime(df[date_col])
    out = {}
    for name in SPLITS:
        lo, hi = cfg["split"][name]
        mask = (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi))
        out[name] = df.loc[mask].reset_index(drop=True)
    return out


def get_train_valid(
    df: pd.DataFrame, date_col: str = "issue_d", cfg: dict | None = None
) -> dict[str, pd.DataFrame]:
    """Train and validation frames only. Modelling code must call this, never ``get_test``."""
    split = time_split(df, date_col, cfg)
    return {k: split[k] for k in ("train", "valid")}


def get_test(
    df: pd.DataFrame,
    date_col: str = "issue_d",
    cfg: dict | None = None,
    work_dir: Path | None = None,
    caller: str | None = None,
) -> pd.DataFrame:
    """Return the out-of-time test frame, only after the model has been frozen.

    Every call is appended to ``reports/test_access.log`` (UTC time, frozen commit, caller).

    Raises:
        FrozenConfigMissingError: If ``reports/frozen_config.json`` does not exist.
    """
    root = Path(work_dir) if work_dir else resolve_work_dir(cfg)
    frozen = root / "reports" / "frozen_config.json"
    if not frozen.is_file():
        raise FrozenConfigMissingError(f"{frozen} not found: run `make freeze` before reading the test set.")
    commit = json.loads(frozen.read_text()).get("git_commit", "unknown")
    test = time_split(df, date_col, cfg)["test"]
    who = caller or Path(inspect.stack()[1].filename).name
    stamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    with open(frozen.parent / "test_access.log", "a") as fh:
        fh.write(f"{stamp}\t{commit}\t{who}\trows={len(test)}\n")
    return test
