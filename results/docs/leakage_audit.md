# Leakage audit

A model may only use information that is known on the decision date (`issue_d`). This file
records which columns of the raw Lending Club file are used and why the others are not.
Run-specific numbers (population size, bad rate per split, gate results) are written by the
pipeline to `reports/` (`population_summary.csv`, `leakage_checks.json`).

## Policy: allowlist
`src/leakage.py::ALLOWED_FEATURES` is the only source of model features. A column that is not
on the list cannot reach a model: `assert_allowed_features` raises before training.

## Excluded on purpose
| Group | Columns | Reason |
|---|---|---|
| Benchmark only | `grade`, `sub_grade`, `int_rate` | Lending Club's own risk assessment. Used to benchmark the model, never as a feature. |
| Proxy of the rate | `installment` | `installment` is a function of `loan_amnt`, `int_rate` and `term`; a model could rebuild `int_rate` from it. `payment_to_income` is dropped for the same reason. |
| Known after approval | `funded_amnt`, `funded_amnt_inv` | Funding follows the approval decision. `funded_amnt` is kept only to size the loss in `strategy.py`. |
| Post-origination | `total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `next_pymnt_d`, `out_prncp*`, `last_credit_pull_d`, `last_fico_range_*`, `pymnt_plan`, `debt_settlement_flag`, `hardship_*`, `settlement_*`, `loan_status` | Only known once the loan is running or finished. `recoveries` is used only to estimate LGD from training defaults. |
| Identifiers and time | `id`, `issue_d`, year and month | Not borrower characteristics; time would create a spurious signal. |
| Free text, high cardinality, fair lending | `addr_state`, `zip_code`, `emp_title`, `title`, `desc`, `url`, `member_id` | Free text, sparse categories or geographic proxy risk. |
| Late-introduced | `open_acc_6m`, `il_util`, `inq_last_12m`, `max_bal_bc`, `all_util`, `sec_app_*` | Populated only for late vintages; availability change creates artificial drift. |

## Population
- 36-month loans only: 60-month loans issued after 2013 are not matured in the file (right
  censoring), which biases their bad rate.
- Target: `Charged Off` or `Default` = 1, `Fully Paid` = 0. Statuses such as `Current`, `Late`,
  `In Grace Period` and "Does not meet the credit policy..." are excluded.
- Footer lines of the raw file (`Total amount funded in policy code ...`) are dropped by
  requiring a numeric `id`.

## Run decisions
- Gate L7 flagged tot_coll_amt, tot_cur_bal and total_rev_hi_lim: their missing rate jumps by about 83 pp between months of the training period (the fields are not populated for the earliest 2012 loans). They are excluded through features.exclude in config.yaml. No gate threshold was changed.
