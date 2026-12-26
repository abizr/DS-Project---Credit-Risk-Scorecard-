"""Feature allowlist and leakage vocabulary.

Only columns known at the decision date (``issue_d``) may enter a model. ``installment`` is a
function of ``loan_amnt``, ``int_rate`` and ``term`` and therefore a proxy of Lending Club's own
risk pricing, so it is excluded together with everything derived from it.
"""

from __future__ import annotations

from collections.abc import Iterable

ALLOWED_RAW_FEATURES: list[str] = [
    "loan_amnt",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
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
    "initial_list_status",
    "application_type",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "pub_rec_bankruptcies",
    "tax_liens",
]
DERIVED_FEATURES: list[str] = ["loan_to_income", "credit_history_years", "fico_avg"]
ALLOWED_FEATURES: list[str] = ALLOWED_RAW_FEATURES + DERIVED_FEATURES
# Raw date column is only an input of ``credit_history_years``; it is not a model feature itself.
CANDIDATE_FEATURES: list[str] = [c for c in ALLOWED_FEATURES if c != "earliest_cr_line"]

BENCHMARK_COLUMNS: list[str] = ["grade", "sub_grade", "int_rate"]
LEAKAGE_COLUMNS: list[str] = [
    "installment",
    "funded_amnt",
    "funded_amnt_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "last_credit_pull_d",
    "last_fico_range_low",
    "last_fico_range_high",
    "pymnt_plan",
    "debt_settlement_flag",
    "loan_status",
    "hardship_flag",
    "settlement_status",
    "id",
    "issue_d",
    "member_id",
    "addr_state",
    "zip_code",
    "emp_title",
    "title",
    "desc",
    "url",
]


def assert_allowed_features(columns: Iterable[str]) -> None:
    """Raise ``ValueError`` if any column is not an allowed model feature.

    The message separates benchmark-only columns, known leakage or proxy columns and columns that
    are simply not on the allowlist.
    """
    bad = [c for c in columns if c not in ALLOWED_FEATURES]
    if not bad:
        return
    bench = [c for c in bad if c in BENCHMARK_COLUMNS]
    leak = [c for c in bad if c in LEAKAGE_COLUMNS]
    other = [c for c in bad if c not in bench and c not in leak]
    parts = []
    if bench:
        parts.append(f"benchmark only (never a feature): {bench}")
    if leak:
        parts.append(f"post-origination, proxy or identifier columns: {leak}")
    if other:
        parts.append(f"not on the allowlist: {other}")
    raise ValueError("Columns not allowed as model features - " + "; ".join(parts))


def feature_columns(columns: Iterable[str], exclude: Iterable[str] = ()) -> list[str]:
    """Return the candidate model features present in ``columns``, in allowlist order.

    ``exclude`` (``features.exclude`` in config.yaml) drops candidates, for example after gate L7
    flagged them. It can only remove features, never add one outside the allowlist.
    """
    present, dropped = set(columns), set(exclude)
    return [c for c in CANDIDATE_FEATURES if c in present and c not in dropped]
