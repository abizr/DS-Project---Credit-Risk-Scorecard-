# CLAUDE.md - project context for coding agents

## Goal
Portfolio credit risk scorecard (PD model, validation, monitoring, cut-off strategy) on public
Lending Club data. It is a portfolio project on US data, not professional experience.

## Data and definitions
- Source: Lending Club accepted loans (`accepted_2007_to_2018Q4.csv`), read from `paths.raw_csv`
  or `/kaggle/input` (see `src/paths.py`). Never commit data.
- Population: `term` = 36 months only (60 month loans are right-censored in the file).
- Target `bad`: 1 = `Charged Off` or `Default`, 0 = `Fully Paid`; other statuses are excluded.
- Split by `issue_d`: train 2012-2013, valid 2014, test (out-of-time) 2015. Never split randomly.

## Mistakes to avoid
- Only `ALLOWED_FEATURES` in `src/leakage.py` may enter a model. `installment` and anything built
  from it are proxies of `int_rate`. `grade`, `sub_grade`, `int_rate` are benchmark only.
- Fit binning, selection, imputation, coefficients, LGD, bands and PSI baselines on train only.
- Valid is for tuning and cut-off choice. Test is read once, after `make freeze`, through `get_test`.
- OOT AUC above about 0.72 means: suspect leakage and investigate before reporting.
- Never edit gate thresholds to make a gate pass.

## Output format
Reports follow Findings, Business impact, Recommendation. Numbers come from `reports/metrics.json`.

## Spark
Local mode only (`master local[*]`). Use `sampling.sample_frac` if memory is short.

## Other files
`docs/leakage_audit.md`, `docs/assumptions.md`.
