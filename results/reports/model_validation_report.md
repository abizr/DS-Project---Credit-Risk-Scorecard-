# Model Validation Report: Credit Risk Scorecard

Portfolio project on public US Lending Club data. Run date 2026-12-26, commit `ac8945e2b7ee47cbd7762c67b149fbf42c5ea1a8`, seed 42.

## 1. Purpose and scope

This report validates a probability-of-default (PD) scorecard for 36-month consumer loans: discrimination, calibration, stability, out-of-time backtesting and a benchmark against the lender's own grade. The model was built by the author as a portfolio exercise and is not a production model.

## 2. Data

Population: 36-month loans with a final outcome. Target `bad` = 1 for `Charged Off` or `Default`, 0 for `Fully Paid`; loans that are still open are excluded. Splits follow the issue date: train 2012-2013, validation 2014, out-of-time test 2015.

| Split | Loans | Bad loans | Bad rate |
|---|---|---|---|
| train | 143,892 | 18,281 | 12.7% |
| valid | 162,570 | 22,315 | 13.7% |
| test | 283,026 | 42,132 | 14.9% |

## 3. Methodology

- **Champion:** optimal binning with weight of evidence, selection by information value (IV >= 0.02) and a correlation filter (|r| <= 0.70), logistic regression on WoE, scaled to points (base 600, 20 points to double the odds).
- **Challenger:** LightGBM with early stopping and a small grid chosen on the validation split.
- **No leakage by construction:** feature allowlist, every statistic fitted on the training split, validation used only for tuning and the cut-off choice, test set read once after the model was frozen.

## 4. Discrimination and ranking

| Model | Split | AUC | Gini | KS |
|---|---|---|---|---|
| Scorecard (champion) | train | 0.652 | 0.304 | 0.220 |
| Scorecard (champion) | valid | 0.647 | 0.295 | 0.213 |
| Scorecard (champion) | test | 0.649 | 0.298 | 0.215 |
| LightGBM (challenger) | train | 0.699 | 0.397 | 0.286 |
| LightGBM (challenger) | valid | 0.664 | 0.327 | 0.236 |
| LightGBM (challenger) | test | 0.665 | 0.330 | 0.239 |

Train-to-validation AUC gap 0.005; validation-to-test AUC gap -0.002.

## 5. Calibration

Out-of-time test, equal-count bins of the scorecard PD.

| Bin | Loans | Mean predicted PD | Observed bad rate |
|---|---|---|---|
| 1 | 28,303 | 4.1% | 4.4% |
| 2 | 28,303 | 6.5% | 7.7% |
| 3 | 28,302 | 8.0% | 10.0% |
| 4 | 28,303 | 9.5% | 11.7% |
| 5 | 28,302 | 10.9% | 13.7% |
| 6 | 28,303 | 12.4% | 15.5% |
| 7 | 28,302 | 14.1% | 17.1% |
| 8 | 28,303 | 16.2% | 19.6% |
| 9 | 28,302 | 19.0% | 22.1% |
| 10 | 28,303 | 25.0% | 27.1% |

## 6. Stability (PSI)

Score PSI against the training population: maximum 0.006 (stable). Rule: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 retrain.

| Issue quarter | Score PSI | Status |
|---|---|---|
| 2014Q1 | 0.002 | stable |
| 2014Q2 | 0.002 | stable |
| 2014Q3 | 0.002 | stable |
| 2014Q4 | 0.005 | stable |
| 2015Q1 | 0.002 | stable |
| 2015Q2 | 0.001 | stable |
| 2015Q3 | 0.004 | stable |
| 2015Q4 | 0.006 | stable |

| Issue quarter | Loans | AUC | KS |
|---|---|---|---|
| 2014Q1 | 34,074 | 0.640 | 0.207 |
| 2014Q2 | 37,881 | 0.650 | 0.222 |
| 2014Q3 | 40,595 | 0.653 | 0.221 |
| 2014Q4 | 50,020 | 0.645 | 0.212 |
| 2015Q1 | 56,568 | 0.645 | 0.217 |
| 2015Q2 | 64,222 | 0.646 | 0.215 |
| 2015Q3 | 73,567 | 0.653 | 0.219 |
| 2015Q4 | 88,669 | 0.650 | 0.217 |

## 7. Backtesting by vintage

| Issue year | Loans | Predicted PD | Actual bad rate |
|---|---|---|---|
| 2012 | 43,470 | 12.7% | 13.6% |
| 2013 | 100,422 | 12.7% | 12.3% |
| 2014 | 162,570 | 13.0% | 13.7% |
| 2015 | 283,026 | 12.6% | 14.9% |

## 8. Benchmark vs Lending Club grade

On the out-of-time test the scorecard reaches AUC 0.649 against 0.668 for the lender's own grade (A = lowest risk). The grade is not a model input.

## 9. Champion vs challenger and explainability

Test AUC: scorecard 0.649, LightGBM 0.665. The scorecard is explainable per variable and bin (`reports/scorecard_points.csv`); the challenger is explained with SHAP.

| Feature (SHAP) | Mean |SHAP| |
|---|---|
| fico_range_low | 0.247 |
| annual_inc | 0.162 |
| inq_last_6mths | 0.137 |
| loan_to_income | 0.115 |
| dti | 0.108 |
| purpose | 0.093 |
| revol_bal | 0.092 |
| home_ownership | 0.083 |
| open_acc | 0.076 |
| mths_since_last_delinq | 0.068 |

| Feature (IV) | Information value |
|---|---|
| fico_range_low | 0.132 |
| annual_inc | 0.099 |
| loan_to_income | 0.048 |
| dti | 0.042 |
| home_ownership | 0.035 |
| revol_util | 0.030 |
| inq_last_6mths | 0.028 |
| purpose | 0.025 |
| credit_history_years | 0.023 |

## 10. Leakage controls

| Gate | Result | Value | Threshold | Detail |
|---|---|---|---|---|
| L1 allowlist | PASS | 28.000 | all features allowed | 28 features |
| L2 split integrity | PASS | 18281.000 | ordered, disjoint, >= 5000 bads per split | bads per split: {'train': 18281, 'valid': 22315} |
| L3 fit on train only | PASS | n/a | stored stats == train stats | ok |
| L4 label shuffle | PASS | 0.487 | AUC in [0.47, 0.53] | AUCs {'scorecard': 0.503, 'lightgbm': 0.487} |
| L5 single-feature AUC | PASS | 0.596 | <= 0.7 | no feature above the limit |
| L6 int_rate proxy | PASS | 0.327 | |corr| <= 0.8, R2 <= 0.7 | max |corr| 0.636, R2 0.327 |
| L7 monthly availability | PASS | 25.764 | jump < 30 pp | stable availability |
| L8 generalization gap (scorecard) | PASS | 0.005 | train-valid <= 0.05, valid-test <= 0.03 | train-valid gap 0.005; valid-test not evaluated yet |
| L8 generalization gap (lightgbm) | PASS | 0.035 | train-valid <= 0.05, valid-test <= 0.03 | train-valid gap 0.035; valid-test not evaluated yet |
| L9 attribution concentration | PASS | 0.158 | SHAP share <= 0.4, IV <= 0.5 | top SHAP share 16% (fico_range_low), max IV 0.13 |
| L10 plausibility | PASS | 0.664 | AUC <= 0.72 | AUCs {'scorecard_valid': np.float64(0.647), 'lightgbm_valid': np.float64(0.664)} |
| L2 split integrity | PASS | 18281.000 | ordered, disjoint, >= 5000 bads per split | bads per split: {'train': 18281, 'valid': 22315, 'test': 42132} |
| L8 generalization gap (scorecard) incl. test | PASS | 0.005 | train-valid <= 0.05, valid-test <= 0.03 | train-valid gap 0.005; valid-test gap -0.002 |
| L8 generalization gap (lightgbm) incl. test | PASS | 0.035 | train-valid <= 0.05, valid-test <= 0.03 | train-valid gap 0.035; valid-test gap -0.001 |
| L10 plausibility | PASS | 0.665 | AUC <= 0.72 | AUCs {'scorecard_valid': 0.647, 'scorecard_test': 0.649, 'lightgbm_valid': 0.664, 'lightgbm_test': 0.665} |

## 11. Limitations

- US data: the model is trained on US peer-to-peer loans, not Indonesian banking data; the levels of risk do not transfer.
- Selection bias and no reject inference: only approved and funded loans are observed.
- Only 36-month loans are used; 60-month loans are not fully observed in the file.
- LGD is empirical and simple (recoveries over funded amount); principal repaid before default is ignored, which overstates loss.
- Monitoring and the cut-off strategy are short versions; no automated retraining, pricing or profit optimisation.
- A fair lending analysis was not performed; geographic variables were excluded for that reason.
- The test-access log covers one session; not tuning on test results is a discipline of the author, not a technical guarantee.

## 12. Conclusion and recommendations

The scorecard keeps its ranking power out of time (test AUC 0.649, Gini 0.298, KS 0.215) and is stable (score PSI 0.006). Recommended cut-off 540 points: approval rate 63.4% with a bad rate of 10.8% among approved loans against 14.9% overall. Retrain when the score PSI exceeds 0.25.

## Appendix

Scorecard points: `reports/scorecard_points.csv`. Candidate model features (31): loan_amnt, emp_length, home_ownership, annual_inc, verification_status, purpose, dti, delinq_2yrs, fico_range_low, fico_range_high, inq_last_6mths, mths_since_last_delinq, mths_since_last_record, mths_since_last_major_derog, open_acc, pub_rec, revol_bal, revol_util, total_acc, initial_list_status, application_type, collections_12_mths_ex_med, acc_now_delinq, tot_coll_amt, tot_cur_bal, total_rev_hi_lim, pub_rec_bankruptcies, tax_liens, loan_to_income, credit_history_years, fico_avg.
