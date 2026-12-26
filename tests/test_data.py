import gzip

import duckdb
import pandas as pd
import pytest

from src.data import build_population
from src.synthetic import make_loans


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    df = make_loans(4000, seed=11)
    df.loc[df.index[:20], "loan_status"] = "Does not meet the credit policy. Status:Fully Paid"
    path = tmp_path_factory.mktemp("raw") / "accepted.csv"
    df.to_csv(path, index=False)
    with open(path, "a") as fh:  # footer lines as in the real file
        fh.write("\n\nTotal amount funded in policy code 1: 1465324575\n")
        fh.write("Total amount funded in policy code 2: 521953170\n")
    return df, path


def _read(p):
    return duckdb.sql(f"select * from read_parquet('{p}')").df()


def test_excludes_unresolved_statuses_and_footer(raw, tmp_path):
    df, path = raw
    pop = _read(build_population(path, tmp_path / "pop.parquet"))
    ok = df["loan_status"].isin(["Fully Paid", "Charged Off", "Default"]) & (df["term"] == " 36 months")
    assert len(pop) == ok.sum() and pop["id"].is_unique


def test_only_36_month_term(raw, tmp_path):
    pop = _read(build_population(raw[1], tmp_path / "pop.parquet"))
    assert set(pop["term_months"]) == {36}


def test_bad_mapping(raw, tmp_path):
    df, path = raw
    pop = _read(build_population(path, tmp_path / "pop.parquet")).merge(df[["id", "loan_status"]], on="id")
    expect = pop["loan_status"].isin(["Charged Off", "Default"]).astype(int)
    assert (pop["bad"] == expect).all() and set(pop["bad"]) == {0, 1}


def test_columns_exclude_post_origination_and_installment(raw, tmp_path):
    cols = set(_read(build_population(raw[1], tmp_path / "pop.parquet")).columns)
    assert not cols & {"total_pymnt", "installment", "loan_status", "out_prncp", "last_pymnt_d"}
    assert {"issue_d", "issue_year", "bad", "grade", "int_rate", "funded_amnt", "recoveries"} <= cols


def test_dates_are_parsed(raw, tmp_path):
    pop = _read(build_population(raw[1], tmp_path / "pop.parquet"))
    assert pd.api.types.is_datetime64_any_dtype(pop["issue_d"])
    assert pop["issue_year"].between(2012, 2015).all()


def test_reads_gzip_directly(raw, tmp_path):
    gz = tmp_path / "accepted.csv.gz"
    gz.write_bytes(gzip.compress(raw[1].read_bytes()))
    assert len(_read(build_population(gz, tmp_path / "pop.parquet"))) > 1000


def test_sample_is_deterministic(raw, tmp_path):
    a = _read(build_population(raw[1], tmp_path / "a.parquet", sample_frac=0.5, seed=42))
    b = _read(build_population(raw[1], tmp_path / "b.parquet", sample_frac=0.5, seed=42))
    c = _read(build_population(raw[1], tmp_path / "c.parquet", sample_frac=0.5, seed=7))
    full = _read(build_population(raw[1], tmp_path / "f.parquet"))
    assert sorted(a["id"]) == sorted(b["id"]) and sorted(a["id"]) != sorted(c["id"])
    assert 0.4 < len(a) / len(full) < 0.6


def test_missing_raw_columns_give_one_clear_error(raw, tmp_path):
    df, _ = raw
    path = tmp_path / "short.csv"
    df.drop(columns=["dti", "tax_liens"]).to_csv(path, index=False)
    with pytest.raises(ValueError) as err:
        build_population(path, tmp_path / "pop.parquet")
    msg = str(err.value)
    assert "dti" in msg and "tax_liens" in msg and "01_population.sql" in msg


def test_required_columns_match_the_sql_file():
    from src.data import REQUIRED_RAW_COLUMNS, SQL_FILE

    sql = SQL_FILE.read_text()
    assert all(c in sql for c in REQUIRED_RAW_COLUMNS)
    assert {"id", "issue_d", "term", "loan_status", "recoveries", "funded_amnt"} <= set(REQUIRED_RAW_COLUMNS)
