"""``make data``: raw CSV -> population parquet with the ``bad`` target."""

from __future__ import annotations

import duckdb

from scripts._common import processed_dir, reports_dir, setup
from src.data import build_population
from src.paths import resolve_raw_csv
from src.utils import get_logger

log = get_logger("build_data")


def main() -> None:
    cfg, work = setup()
    raw = resolve_raw_csv(cfg)
    out = build_population(
        raw, processed_dir(work) / "population.parquet", cfg["sampling"]["sample_frac"], cfg["seed"]
    )
    summary = duckdb.sql(
        f"select issue_year, count(*) as n, sum(bad) as bads, avg(bad) as bad_rate "
        f"from read_parquet('{out}') group by 1 order by 1"
    ).df()
    summary.to_csv(reports_dir(work) / "population_summary.csv", index=False)
    log.info("population by issue year:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
