"""``make features``: population parquet -> feature table (PySpark, local mode)."""

from __future__ import annotations

from scripts._common import processed_dir, setup
from src.features import build_features, get_spark


def main() -> None:
    _, work = setup()
    spark = get_spark()
    try:
        build_features(spark, processed_dir(work) / "population.parquet", processed_dir(work) / "features")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
