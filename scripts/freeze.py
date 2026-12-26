"""``make freeze``: choose the cut-off on validation, then lock the model before the test set is read."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from scripts._common import load_artifacts, load_features, load_models, setup
from src.config import REPO_ROOT
from src.freeze import freeze
from src.split import get_train_valid
from src.strategy import choose_cutoff, cutoff_curve
from src.utils import get_logger

log = get_logger("freeze")


def main() -> None:
    cfg, work = setup()
    s = get_train_valid(load_features(work))
    train, valid = s["train"], s["valid"]
    card, _ = load_models(work)
    art = load_artifacts(work)
    step = 5
    t_score = card.score(train)
    grid = np.arange(np.floor(t_score.min() / step) * step, np.ceil(t_score.max() / step) * step + 1, step)
    curve = cutoff_curve(valid.assign(score=card.score(valid)), "score", "bad", grid)
    base = float(valid["bad"].mean())
    cutoff = choose_cutoff(curve, base, cfg["strategy"]["target_bad_rate_ratio"])
    if cutoff is None:
        sys.exit(
            "no cut-off on the validation curve meets the target bad rate; revisit strategy.target_bad_rate_ratio"
        )
    path = freeze(
        work,
        extra={
            "cutoff_score": cutoff,
            "band_edges": art["band_edges"],
            "lgd": art["lgd"],
            "valid_bad_rate": base,
            "target_bad_rate_ratio": cfg["strategy"]["target_bad_rate_ratio"],
        },
    )
    log.info("frozen: %s (cut-off %.0f)", path, cutoff)
    if work.resolve() == REPO_ROOT:
        subprocess.run(["git", "-C", str(REPO_ROOT), "tag", "-f", "pre-test-freeze"], capture_output=True)


if __name__ == "__main__":
    main()
