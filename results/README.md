# Credit Risk Scorecard: PD model, validation, monitoring and cut-off strategy

An end-to-end credit risk modelling project on public Lending Club data: a weight-of-evidence
scorecard (champion) and a LightGBM challenger, validated out of time, with automated data-leakage
gates, monitoring and a cut-off strategy.

**This is a portfolio project on public US peer-to-peer lending data. It is not professional experience, and the model is not a production model.**

## Results

<!-- RESULTS:START -->
Out-of-time test (loans issued in 2015, run 2026-12-26):

| Model | AUC | Gini | KS |
|---|---|---|---|
| Scorecard (champion) | 0.649 | 0.298 | 0.215 |
| LightGBM (challenger) | 0.665 | 0.330 | 0.239 |

Lending Club grade benchmark AUC: 0.668. Recommended cut-off 540 points: approval 63.4%, approved bad rate 10.8% vs 14.9% overall.
<!-- RESULTS:END -->

Figures (created by the pipeline in `reports/figures/`): ROC and KS on the out-of-time test, calibration, score distribution, PSI by quarter, cut-off curve, bad rate by risk band.

## Problem

A lender must decide whom to approve and at what risk. The model estimates the probability of default (PD) of a new loan at the application date and turns it into a score with a recommended cut-off.

## Data and population

- Source: Lending Club accepted loans 2007-2018 (public; obtain `accepted_2007_to_2018Q4.csv` from the Kaggle dataset *All Lending Club loan data* and check its terms of use).
- Population: 36-month loans with a final outcome. 60-month loans issued after 2013 are not fully observed in the file.
- Target `bad`: `Charged Off` or `Default` = 1, `Fully Paid` = 0; open loans are excluded.
- Time split by issue date: train 2012-2013, validation 2014, out-of-time test 2015.

## Approach

```
raw csv -> SQL (DuckDB): population + target -> PySpark: features -> scorecard + LightGBM
        -> leakage gates (train/valid only) -> freeze -> evaluate once on test
        -> monitoring (PSI, AUC/KS by quarter) -> cut-off, expected loss, risk bands -> reports
```

- **Champion:** optimal binning with WoE, selection by information value and correlation, logistic regression, points scaled to 600 at 50:1 odds with 20 points to double the odds.
- **Challenger:** LightGBM with early stopping and a small grid chosen on validation.
- **Strategy:** the cut-off is the lowest one on the validation curve whose approved bad rate is at most 75% of the validation bad rate; effects are reported on the test set (approval rate, expected loss vs realised loss, five risk bands).

## Leakage controls

| Control | What it prevents |
|---|---|
| Feature allowlist (`src/leakage.py`) | post-origination columns, identifiers, free text |
| No `installment`, `grade`, `sub_grade`, `int_rate` as features | proxies of the lender's own risk pricing |
| Everything fitted on train only; time split, never random | contamination of validation and test |
| `get_test` needs `reports/frozen_config.json`; each access is logged | tuning on the test set |
| Gates L1-L10 (allowlist, split integrity, train-only fitting, label shuffle, single-feature AUC, `int_rate` proxy, monthly availability, generalization gap, attribution concentration, plausibility) | leakage and overfitting that the controls above miss |

Thresholds live in `config.yaml`. A failed gate stops the pipeline; the fix is to remove the cause, never to relax the threshold.

## Limitations

US data, not Indonesian banking data; approved loans only (no reject inference); only 36-month loans; simple empirical LGD; monitoring and strategy are short versions; no fair lending analysis; the test-access log covers one session. See `reports/model_validation_report.md` once generated.

## How to run

The Lending Club file is about 1.6 GB. You do not need to download it: run the pipeline in a Kaggle notebook.

1. Develop and check locally on synthetic data: `make setup` (exact pins in `requirements.txt`), `make test`, `make smoke` (runs every stage on generated data; the numbers are not results).
2. Push the repository to GitHub, create a Kaggle notebook, add the dataset as input and import `notebooks/00_kaggle_run.ipynb`.
3. The runner installs only what a notebook image lacks (`requirements-kaggle.txt`, lower bounds, no core packages) and never replaces numpy, pandas or scikit-learn. Run its stages one cell at a time: Stage 1 (`make data features train leakage`), Stage 2 (`make freeze`), Stage 3 (`make evaluate monitor report notebooks`), Stage 4 (`make package`).
4. Download `results.zip` (it includes the filled README and the executed notebooks), unzip it into the repository, then commit and push.

With the file on disk, `make all` runs everything locally (set `RAW_CSV` or `paths.raw_csv`).

## Repository structure

```
config.yaml        dates, thresholds, paths (single source of truth)
sql/               population and target (DuckDB)
src/               leakage, features, scorecard, challenger, validate, monitor, strategy, report, plots
scripts/           one module per pipeline stage, smoke test
notebooks/         00 Kaggle runner, 01 EDA, 02 modelling, 03 validation, 04 monitoring and strategy
tests/             pytest suite (synthetic data, injected leakage)
reports/, docs/    generated reports, leakage audit
```

## Tech stack

Python, DuckDB, PySpark (local mode), pandas, scikit-learn, optbinning, LightGBM, SHAP, matplotlib, pytest, ruff.
