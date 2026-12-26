# Assumptions and potential issues

Written by the author at the end of the build (see the plan: audit of assumptions). Items marked
**Open** need a decision or a check on the real data.

| # | Assumption or issue | Impact | Status |
|---|---|---|---|
| 1 | The raw file keeps the Lending Club column names of `accepted_2007_to_2018Q4.csv`. | A renamed column breaks `sql/01_population.sql` with a clear DuckDB error. | Open: confirm on the real file |
| 2 | 36-month loans issued in 2015 are fully matured in a file that ends in 2018. | Right censoring would lower the test bad rate. | Open: compare bad rate per issue month at `make data` |
| 3 | A failed or charged-off loan has an outcome known within the file window. | Late defaults after the snapshot are labelled `Fully Paid` only if the status says so; none are guessed. | Accepted |
| 4 | LGD = 1 - recoveries / funded amount, from training defaults. Principal repaid before default is ignored. | Overstates loss (conservative); expected loss rate is therefore an upper estimate. | Accepted, listed as limitation |
| 5 | Population is approved loans only. | Selection bias; no reject inference. | Accepted, listed as limitation |
| 6 | Cut-off rule: lowest cut-off whose approved bad rate on validation is at most 0.75 x the validation bad rate. | The ratio is a business choice that the data cannot fix. | Open: confirm the ratio with the business |
| 7 | Time effects: bad rate drifts upward over vintages. | The scorecard under-predicts later vintages (see calibration and backtest). | Reported, not corrected |
| 8 | Test-set access is logged per session only. | Not tuning on test is a discipline, not a technical guarantee. | Accepted, listed as limitation |
| 9 | `emp_length` is turned into numeric years; `earliest_cr_line` into `credit_history_years`. | Other parsing (e.g. `n/a` as unknown) is a choice. | Accepted |
| 10 | Spark local mode with default memory 2 GB. | May be short for 1M+ rows; use `sampling.sample_frac` for a first run. | Open: depends on the Kaggle machine |
