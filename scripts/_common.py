"""Helpers shared by the pipeline stages (``make data`` ... ``make report``)."""

from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path

import joblib
import pandas as pd

from src.challenger import predict_pd
from src.config import load_config
from src.freeze import current_git_commit
from src.paths import resolve_work_dir
from src.split import FrozenConfigMissingError
from src.utils import set_seed


def setup() -> tuple[dict, Path]:
    """Load the config, resolve the work directory and seed every random generator."""
    cfg = load_config()
    set_seed(cfg["seed"])
    return cfg, resolve_work_dir(cfg)


def processed_dir(work: Path) -> Path:
    d = work / "data" / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def reports_dir(work: Path) -> Path:
    d = work / "reports"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def load_features(work: Path, include_test: bool = False) -> pd.DataFrame:
    """Read the feature table. Test rows are dropped unless the model has been frozen.

    Raises:
        FrozenConfigMissingError: If ``include_test`` is set before ``reports/frozen_config.json`` exists.
    """
    cfg = load_config()
    df = pd.read_parquet(processed_dir(work) / "features")
    df["issue_d"] = pd.to_datetime(df["issue_d"])
    if include_test:
        if not (work / "reports" / "frozen_config.json").is_file():
            raise FrozenConfigMissingError("test rows requested before `make freeze`")
        return df
    return df[df["issue_d"] <= pd.Timestamp(cfg["split"]["valid"][1])].reset_index(drop=True)


def scorecard_params(cfg: dict) -> dict:
    s = cfg["scorecard"]
    return {
        "base_score": s["base_score"],
        "base_odds": s["base_odds"],
        "pdo": s["pdo"],
        "iv_min": s["iv_min"],
        "corr_max": s["corr_max"],
    }


def load_models(work: Path):
    """Return ``(scorecard, lightgbm)`` saved by ``make train``."""
    return joblib.load(work / "models" / "scorecard.joblib"), joblib.load(work / "models" / "lgbm.joblib")


def load_artifacts(work: Path) -> dict:
    return json.loads((work / "models" / "train_artifacts.json").read_text())


def score_frame(card, lgbm, df: pd.DataFrame) -> pd.DataFrame:
    """Add ``score``, ``pd_scorecard`` and ``pd_lgbm`` columns."""
    out = df.copy()
    out["score"] = card.score(df)
    out["pd_scorecard"] = card.predict_pd(df)
    out["pd_lgbm"] = predict_pd(lgbm, df)
    return out


def split_summary(splits: dict[str, pd.DataFrame]) -> dict:
    return {
        k: {"n": int(len(v)), "bads": int(v["bad"].sum()), "bad_rate": float(v["bad"].mean())}
        for k, v in splits.items()
    }


def run_metadata(cfg: dict, splits: dict[str, pd.DataFrame]) -> dict:
    import lightgbm
    import numpy
    import optbinning
    import pandas
    import pyspark
    import sklearn

    return {
        "git_commit": current_git_commit(),
        "date": dt.date.today().isoformat(),
        "python": platform.python_version(),
        "libraries": {
            "pandas": pandas.__version__,
            "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "optbinning": optbinning.__version__,
            "pyspark": pyspark.__version__,
        },
        "seed": cfg["seed"],
        "smoke": __import__("os").environ.get("SMOKE") == "1",
        "splits": split_summary(splits),
    }
