"""Feature engineering with PySpark (local mode). Row-wise transformations only.

No statistic is computed across rows here (no group means, no global medians): anything that
needs data-dependent state is fitted on the training split in Python.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.leakage import ALLOWED_RAW_FEATURES, DERIVED_FEATURES, assert_allowed_features
from src.utils import get_logger

log = get_logger(__name__)
ID_COLUMNS = ["id", "issue_d", "issue_year", "bad"]
BENCHMARK_AUDIT = ["grade", "sub_grade", "int_rate"]
LOSS_COLUMNS = ["funded_amnt", "recoveries"]  # only used by strategy.py (EAD and LGD)


def get_spark(app_name: str = "credit-risk-scorecard", driver_memory: str = "2g") -> SparkSession:
    """Create (or reuse) a local Spark session."""
    return (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def _emp_length_years(col: F.Column) -> F.Column:
    """``'10+ years'`` -> 10, ``'< 1 year'`` -> 0, ``'n/a'`` or null -> null."""
    return (
        F.when(col.isNull() | (col == "n/a"), F.lit(None).cast("double"))
        .when(col.startswith("<"), F.lit(0.0))
        .otherwise(F.regexp_extract(col, r"(\d+)", 1).cast("double"))
    )


def _transform(df: DataFrame) -> DataFrame:
    issue = F.col("issue_d").cast("date")
    return (
        df.withColumn("emp_length", _emp_length_years(F.col("emp_length")))
        .withColumn(
            "loan_to_income", F.when(F.col("annual_inc") > 0, F.col("loan_amnt") / F.col("annual_inc"))
        )
        .withColumn(
            "credit_history_years", F.datediff(issue, F.col("earliest_cr_line").cast("date")) / 365.25
        )
        .withColumn("fico_avg", (F.col("fico_range_low") + F.col("fico_range_high")) / 2.0)
    )


def build_features(spark: SparkSession, population_parquet: Path, out_parquet: Path) -> Path:
    """Build the model table from the population parquet.

    The output holds identifiers, the target, the allowed features, the benchmark columns
    (``grade``, ``sub_grade``, ``int_rate``) and the two loss columns used for LGD and EAD.
    ``installment`` and every post-origination column are not read at all.

    Returns:
        ``out_parquet`` (a parquet directory written by Spark).
    """
    df = _transform(spark.read.parquet(str(population_parquet)))
    features = [c for c in ALLOWED_RAW_FEATURES if c != "earliest_cr_line"] + DERIVED_FEATURES
    assert_allowed_features(features)
    out = df.select(*ID_COLUMNS, *BENCHMARK_AUDIT, *LOSS_COLUMNS, *features)
    out.coalesce(1).write.mode("overwrite").parquet(str(out_parquet))
    log.info("features written to %s", out_parquet)
    return Path(out_parquet)
