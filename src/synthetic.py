"""Synthetic loans in the raw Lending Club format, used by tests and ``make smoke``.

The generator mimics the *schema and quirks* of ``accepted_2007_to_2018Q4.csv``
(string dates such as ``Dec-2015``, padded ``term`` strings, post-origination columns,
columns that only exist for late vintages). It carries no real borrower information
and its performance numbers must never be reported as results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EMP_LENGTHS = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
    "n/a",
]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase"]
STATES = ["CA", "NY", "TX", "FL", "IL", "NJ", "PA", "OH", "GA", "VA"]


def _fmt(month_index: np.ndarray) -> np.ndarray:
    """Month index counted from Jan-2012 -> ``Mon-YYYY`` strings."""
    return np.array([f"{MONTHS[m % 12]}-{2012 + m // 12}" for m in month_index])


def _grade(rate: np.ndarray) -> np.ndarray:
    return np.array(list("ABCDEFG"))[np.clip(np.digitize(rate, [8, 11, 14, 17, 20, 23]), 0, 6)]


def make_loans(n: int, seed: int = 0, inject_leak: bool = False) -> pd.DataFrame:
    """Create ``n`` synthetic loans issued between Jan-2012 and Dec-2015.

    Args:
        n: Number of loans.
        seed: Seed of the random generator (same seed gives an identical frame).
        inject_leak: If True, add ``leaky_feature`` (the label plus small noise) so tests
            can prove that the leakage gates catch a target proxy.

    Returns:
        Frame with raw Lending Club columns, including post-origination columns,
        ``grade``/``int_rate``/``installment`` and columns that only exist for late vintages.
    """
    rng = np.random.default_rng(seed)
    month = rng.integers(0, 48, n)
    term = np.where(rng.random(n) < 0.78, 36, 60)
    annual_inc = np.clip(rng.lognormal(11.0, 0.5, n), 12000, 400000).round(0)
    loan_amnt = (rng.integers(40, 1400, n) * 25).astype(float)
    dti = np.clip(rng.normal(17, 8, n), 0, 40).round(2)
    fico_low = np.clip(np.round(rng.normal(690, 30, n) / 5) * 5, 660, 845)
    inq = np.clip(rng.poisson(0.8, n), 0, 6)
    delinq = rng.poisson(0.3, n)
    revol_util = np.clip(rng.normal(50, 25, n), 0, 120).round(1)
    open_acc = np.clip(rng.poisson(11, n), 1, 40)
    hist_years = rng.integers(3, 30, n)
    logit = (
        -1.9
        + 0.025 * (dti - 17)
        - 0.022 * (fico_low - 690)
        + 0.35 * inq
        + 0.15 * delinq
        + 0.012 * (revol_util - 50)
        + 1.2 * (loan_amnt / annual_inc)
        + 0.012 * month
        + rng.normal(0, 0.8, n)
    )
    bad = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    int_rate = np.round(6 + 24 / (1 + np.exp(-(logit + rng.normal(0, 0.3, n) + 0.3))), 2)
    r = int_rate / 1200
    installment = (loan_amnt * r / (1 - (1 + r) ** (-term))).round(2)

    resolved = rng.random(n) < np.where(term == 36, 0.97, np.where(month < 24, 0.6, 0.12))
    status = np.where(bad == 1, "Charged Off", "Fully Paid").astype(object)
    status[bad == 1] = np.where(rng.random((bad == 1).sum()) < 0.05, "Default", "Charged Off")
    odd = np.where(rng.random(n) < 0.5, "Late (31-120 days)", "In Grace Period")
    status = np.where(resolved, status, np.where(term == 36, odd, "Current"))
    paid = np.where(bad == 1, loan_amnt * rng.uniform(0.2, 0.7, n), loan_amnt * (1 + r * term / 2))
    recov = np.where(bad == 1, loan_amnt * rng.uniform(0, 0.12, n), 0.0)

    def maybe_nan(values: np.ndarray, p: float) -> np.ndarray:
        out = values.astype(float)
        out[rng.random(n) < p] = np.nan
        return out

    df = pd.DataFrame(
        {
            "id": 68_000_000 + rng.permutation(n),
            "loan_amnt": loan_amnt,
            "funded_amnt": loan_amnt,
            "term": [f" {t} months" for t in term],
            "int_rate": int_rate,
            "installment": installment,
            "grade": _grade(int_rate),
            "emp_length": rng.choice(EMP_LENGTHS, n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.45, 0.10]),
            "annual_inc": annual_inc,
            "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
            "issue_d": _fmt(month),
            "loan_status": status,
            "purpose": rng.choice(PURPOSES, n, p=[0.55, 0.2, 0.1, 0.1, 0.05]),
            "addr_state": rng.choice(STATES, n),
            "dti": dti,
            "delinq_2yrs": delinq.astype(float),
            "earliest_cr_line": [
                f"{MONTHS[m % 12]}-{2012 + m // 12 - h}" for m, h in zip(month, hist_years, strict=True)
            ],
            "fico_range_low": fico_low,
            "fico_range_high": fico_low + 4,
            "inq_last_6mths": inq.astype(float),
            "mths_since_last_delinq": maybe_nan(rng.integers(1, 80, n), 0.6),
            "mths_since_last_record": maybe_nan(rng.integers(1, 100, n), 0.85),
            "mths_since_last_major_derog": maybe_nan(rng.integers(1, 90, n), 0.75),
            "open_acc": open_acc.astype(float),
            "pub_rec": rng.poisson(0.15, n).astype(float),
            "revol_bal": rng.lognormal(9.3, 1.0, n).round(0),
            "revol_util": revol_util,
            "total_acc": (open_acc + rng.poisson(12, n)).astype(float),
            "initial_list_status": rng.choice(["w", "f"], n),
            "application_type": "Individual",
            "collections_12_mths_ex_med": rng.poisson(0.02, n).astype(float),
            "acc_now_delinq": rng.poisson(0.01, n).astype(float),
            "tot_coll_amt": rng.lognormal(4, 2, n).round(0),
            "tot_cur_bal": rng.lognormal(10.8, 1.0, n).round(0),
            "total_rev_hi_lim": rng.lognormal(9.8, 0.9, n).round(0),
            "pub_rec_bankruptcies": rng.poisson(0.08, n).astype(float),
            "tax_liens": rng.poisson(0.03, n).astype(float),
            "total_pymnt": paid.round(2),
            "recoveries": recov.round(2),
            "out_prncp": 0.0,
            "last_pymnt_d": _fmt(np.minimum(month + 12, 70)),
            "collection_recovery_fee": (recov * 0.1).round(2),
            "open_acc_6m": np.where(month >= 36, rng.poisson(1, n), np.nan),
            "inq_last_12m": np.where(month >= 36, rng.poisson(2, n), np.nan),
        }
    )
    df["sub_grade"] = df["grade"] + "3"
    if inject_leak:
        df["leaky_feature"] = bad + rng.normal(0, 0.15, n)
    return df
