"""Fill the RESULTS block of README.md from reports/metrics.json (run locally after unzipping results.zip)."""

from __future__ import annotations

from scripts._common import setup
from src.config import REPO_ROOT
from src.metrics_io import load_metrics
from src.report import fill_readme_results


def main() -> None:
    _, work = setup()
    readme = REPO_ROOT / "README.md"
    readme.write_text(fill_readme_results(readme.read_text(), load_metrics(work)))
    print(f"updated {readme}")


if __name__ == "__main__":
    main()
