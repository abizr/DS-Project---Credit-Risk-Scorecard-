"""Read and write ``reports/metrics.json``, the single source of every number in the reports."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def _path(work_dir: Path) -> Path:
    return Path(work_dir) / "reports" / "metrics.json"


def load_metrics(work_dir: Path) -> dict:
    """Return the metrics dictionary, or ``{}`` if the file does not exist yet."""
    p = _path(work_dir)
    return json.loads(p.read_text()) if p.is_file() else {}


def update_metrics(work_dir: Path, key: str, value, merge: bool = False) -> Path:
    """Set (or, with ``merge``, extend) one top-level section and write the file atomically."""
    data = load_metrics(work_dir)
    new = _jsonable(value)
    data[key] = {**data.get(key, {}), **new} if merge else new
    p = _path(work_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)
    return p
