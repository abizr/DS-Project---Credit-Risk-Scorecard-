-- Population and target for the credit risk scorecard.
-- Placeholders ($RAW_CSV, $OUT, $SAMPLE_FILTER) are substituted by src/data.py.
COPY (
  WITH raw AS (
    SELECT * FROM read_csv('$RAW_CSV', header = true, all_varchar = true,
                           null_padding = true, ignore_errors = true)
  ),
  typed AS (
    SELECT
      TRY_CAST(id AS BIGINT)                                       AS id,
      CAST(TRY_STRPTIME(issue_d, '%b-%Y') AS DATE)                 AS issue_d,
      CAST(TRY_STRPTIME(earliest_cr_line, '%b-%Y') AS DATE)        AS earliest_cr_line,
      TRY_CAST(trim(replace(term, 'months', '')) AS INTEGER)       AS term_months,
      CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1
           WHEN loan_status = 'Fully Paid' THEN 0 END              AS bad,
      TRY_CAST(loan_amnt AS DOUBLE)                                AS loan_amnt,
      TRY_CAST(funded_amnt AS DOUBLE)                              AS funded_amnt,
      TRY_CAST(replace(int_rate, '%', '') AS DOUBLE)               AS int_rate,
      grade, sub_grade, emp_length, home_ownership, verification_status, purpose,
      initial_list_status, application_type,
      TRY_CAST(annual_inc AS DOUBLE)                               AS annual_inc,
      TRY_CAST(dti AS DOUBLE)                                      AS dti,
      TRY_CAST(delinq_2yrs AS DOUBLE)                              AS delinq_2yrs,
      TRY_CAST(fico_range_low AS DOUBLE)                           AS fico_range_low,
      TRY_CAST(fico_range_high AS DOUBLE)                          AS fico_range_high,
      TRY_CAST(inq_last_6mths AS DOUBLE)                           AS inq_last_6mths,
      TRY_CAST(mths_since_last_delinq AS DOUBLE)                   AS mths_since_last_delinq,
      TRY_CAST(mths_since_last_record AS DOUBLE)                   AS mths_since_last_record,
      TRY_CAST(mths_since_last_major_derog AS DOUBLE)              AS mths_since_last_major_derog,
      TRY_CAST(open_acc AS DOUBLE)                                 AS open_acc,
      TRY_CAST(pub_rec AS DOUBLE)                                  AS pub_rec,
      TRY_CAST(revol_bal AS DOUBLE)                                AS revol_bal,
      TRY_CAST(replace(revol_util, '%', '') AS DOUBLE)             AS revol_util,
      TRY_CAST(total_acc AS DOUBLE)                                AS total_acc,
      TRY_CAST(collections_12_mths_ex_med AS DOUBLE)               AS collections_12_mths_ex_med,
      TRY_CAST(acc_now_delinq AS DOUBLE)                           AS acc_now_delinq,
      TRY_CAST(tot_coll_amt AS DOUBLE)                             AS tot_coll_amt,
      TRY_CAST(tot_cur_bal AS DOUBLE)                              AS tot_cur_bal,
      TRY_CAST(total_rev_hi_lim AS DOUBLE)                         AS total_rev_hi_lim,
      TRY_CAST(pub_rec_bankruptcies AS DOUBLE)                     AS pub_rec_bankruptcies,
      TRY_CAST(tax_liens AS DOUBLE)                                AS tax_liens,
      TRY_CAST(recoveries AS DOUBLE)                               AS recoveries
    FROM raw
    WHERE TRY_CAST(id AS BIGINT) IS NOT NULL   -- drops the footer lines of the real file
  )
  SELECT *, CAST(year(issue_d) AS INTEGER) AS issue_year
  FROM typed
  WHERE term_months = 36 AND bad IS NOT NULL AND issue_d IS NOT NULL
  $SAMPLE_FILTER
) TO '$OUT' (FORMAT PARQUET, COMPRESSION ZSTD);
