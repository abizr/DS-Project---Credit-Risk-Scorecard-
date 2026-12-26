import pandas as pd

from src.synthetic import make_loans

RAW_COLUMNS = [
    "id",
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "revol_bal",
    "revol_util",
    "open_acc",
    "total_acc",
    "total_pymnt",
    "recoveries",
]


def test_make_loans_columns():
    df = make_loans(200, seed=1)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    assert missing == []
    assert df["id"].is_unique


def test_make_loans_is_reproducible():
    assert make_loans(100, 1).equals(make_loans(100, 1))
    assert not make_loans(100, 1).equals(make_loans(100, 2))


def test_make_loans_uses_raw_lending_club_formats():
    df = make_loans(300, seed=3)
    assert set(df["term"].unique()) <= {" 36 months", " 60 months"}
    assert df["issue_d"].str.match(r"^[A-Z][a-z]{2}-\d{4}$").all()
    assert {"Fully Paid", "Charged Off", "Current"} <= set(df["loan_status"])
    years = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.year
    assert years.min() == 2012 and years.max() == 2015


def test_inject_leak_adds_label_proxy():
    clean = make_loans(2000, seed=4)
    leaky = make_loans(2000, seed=4, inject_leak=True)
    assert "leaky_feature" not in clean.columns
    resolved = leaky[leaky["loan_status"].isin(["Fully Paid", "Charged Off"])]
    bad = (resolved["loan_status"] == "Charged Off").astype(int)
    assert abs(resolved["leaky_feature"].corr(bad)) > 0.8
