"""Population and target definition (DuckDB / SQL)."""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.config import REPO_ROOT
from src.utils import get_logger

log = get_logger(__name__)
SQL_FILE = REPO_ROOT / "sql" / "01_population.sql"
REQUIRED_RAW_COLUMNS = [
    "id",
    "issue_d",
    "earliest_cr_line",
    "term",
    "loan_status",
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
    "application_type",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "pub_rec_bankruptcies",
    "tax_liens",
    "recoveries",
]


def _quote(path: Path) -> str:
    return str(path).replace("'", "''")


def check_raw_columns(raw_csv: Path) -> None:
    """Fail early, with every missing name at once, if the raw file lacks a column the SQL reads.

    Raises:
        ValueError: Listing the missing columns and the file to adapt.
    """
    header = duckdb.sql(
        f"SELECT * FROM read_csv('{_quote(Path(raw_csv))}', header = true, all_varchar = true, "
        "null_padding = true, ignore_errors = true) LIMIT 0"
    ).columns
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"The raw file lacks columns that sql/01_population.sql reads: {missing}. "
            "Check that it is accepted_2007_to_2018Q4.csv, or adapt the SQL and src/leakage.py."
        )


def build_population(
    raw_csv: Path, out_parquet: Path, sample_frac: float | None = None, seed: int = 42
) -> Path:
    """Filter the raw file to 36-month, resolved loans and attach the ``bad`` target.

    Args:
        raw_csv: Raw Lending Club CSV (``.gz`` is read directly).
        out_parquet: Output parquet file.
        sample_frac: Optional deterministic sample (hash of ``id`` and ``seed``, thread-safe).
        seed: Sampling seed.

    Returns:
        ``out_parquet``.
    """
    check_raw_columns(raw_csv)
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    sample = ""
    if sample_frac is not None:
        threshold = int(round(sample_frac * 10_000))
        sample = f"AND (hash(CAST(id AS VARCHAR) || '-{int(seed)}') % 10000) < {threshold}"
    sql = (
        SQL_FILE.read_text()
        .replace("$RAW_CSV", _quote(Path(raw_csv)))
        .replace("$OUT", _quote(out_parquet))
        .replace("$SAMPLE_FILTER", sample)
    )
    duckdb.connect().execute(sql)
    log.info("population written to %s", out_parquet)
    return out_parquet
