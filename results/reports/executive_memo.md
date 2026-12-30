# Executive Memo: Credit Risk Scorecard

*Portfolio project on public US Lending Club loans; out-of-time test = 2015 issues. 2026-12-26.*

## Findings

- The scorecard separates good from bad loans out of time: test AUC 0.649, Gini 0.298, KS 0.215. The LightGBM challenger reaches AUC 0.665.
- It sits below the lender's own grade (AUC 0.668).
- Stability: score PSI peaks at 0.006 (stable).

## Business impact

- At a cut-off of 540 points we approve 63.4% of applicants; the bad rate among approved loans is 10.8% against 14.9% for all applicants.
- Expected loss is 8.0% of approved exposure (LGD 93.1%); realised loss was 9.9%.

## Recommendation

- Adopt a cut-off of 540 points, chosen on validation data.
- Band 1 (bad rate 24.7%): Decline
- Band 2 (bad rate 18.5%): Manual review
- Band 3 (bad rate 14.7%): Manual review
- Band 4 (bad rate 11.1%): Approve, standard terms
- Band 5 (bad rate 6.2%): Approve, fast track
- Retrain when the score PSI exceeds 0.25.

*Caveat: US data, approved loans only, simple LGD; not a production model.*
