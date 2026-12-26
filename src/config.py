"""Single source of truth for dates, thresholds and paths (``config.yaml``)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _stringify_dates(obj: Any) -> Any:
    """YAML turns 2012-01-01 into a date object; the code base works with ISO strings."""
    if isinstance(obj, dict):
        return {k: _stringify_dates(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_dates(v) for v in obj]
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()[:10]
    return obj


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def load_config(path: Path | None = None, smoke: bool | None = None) -> dict:
    """Load ``config.yaml``; with ``SMOKE=1`` also apply ``config.smoke.yaml``.

    Args:
        path: Alternative base config file.
        smoke: Force smoke mode on or off. Default: ``SMOKE`` environment variable.

    Returns:
        Nested config dictionary (dates as ISO strings).
    """
    base_path = path or REPO_ROOT / "config.yaml"
    cfg = _stringify_dates(yaml.safe_load(base_path.read_text()))
    use_smoke = os.environ.get("SMOKE") == "1" if smoke is None else smoke
    if use_smoke:
        smoke_cfg = _stringify_dates(yaml.safe_load((REPO_ROOT / "config.smoke.yaml").read_text()))
        cfg = _merge(cfg, smoke_cfg)
    return cfg
