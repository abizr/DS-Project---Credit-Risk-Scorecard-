"""Render the validation report, the executive memo and the README results block from metrics.json.

Every number in the generated text is read from the metrics dictionary: nothing is typed by hand.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.leakage import CANDIDATE_FEATURES

SMOKE_BANNER = (
    "> **SYNTHETIC SMOKE RUN.** The figures below come from generated data used to test the "
    "pipeline. They are not results and must not be quoted."
)
Row = dict


def f3(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def num(v) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


def md_table(rows: list[Row], cols: list[tuple[str, str, object]]) -> str:
    """Markdown table; ``cols`` = (key, header, formatter)."""
    if not rows:
        return "_Not available in this run._\n"
    head = "| " + " | ".join(h for _, h, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join(
        "| " + " | ".join(fmt(r.get(k)) if callable(fmt) else str(r.get(k)) for k, _, fmt in cols) + " |\n"
        for r in rows
    )
    return head + body


def band_policy(bad_rate: float, base_rate: float) -> str:
    """Policy text for a band from its bad rate relative to the portfolio bad rate."""
    ratio = bad_rate / base_rate
    if ratio > 1.25:
        return "Decline"
    if ratio > 0.90:
        return "Manual review"
    if ratio > 0.60:
        return "Approve, standard terms"
    return "Approve, fast track"


def _banner(m: dict) -> str:
    return SMOKE_BANNER + "\n\n" if m["run_metadata"].get("smoke") else ""


def _metric_rows(m: dict) -> list[Row]:
    rows = []
    for model, label in (("scorecard", "Scorecard (champion)"), ("lightgbm", "LightGBM (challenger)")):
        for split in ("train", "valid", "test"):
            rows.append({"model": label, "split": split, **m["validation"][model][split]})
    return rows


def render_validation_report(m: dict, out: Path) -> Path:
    """Write ``model_validation_report.md`` from the metrics dictionary."""
    meta, val, strat, mon, t = m["run_metadata"], m["validation"], m["strategy"], m["monitoring"], m["tables"]
    sc_test, lg_test = val["scorecard"]["test"], val["lightgbm"]["test"]
    split_rows = [{"split": k, **v} for k, v in meta["splits"].items()]
    gate_rows = [{**g, "result": "PASS" if g["passed"] else "FAIL"} for g in m.get("leakage", [])]
    text = f"""# Model Validation Report: Credit Risk Scorecard

Portfolio project on public US Lending Club data. Run date {meta["date"]}, commit `{meta["git_commit"]}`, seed {meta["seed"]}.

{_banner(m)}## 1. Purpose and scope

This report validates a probability-of-default (PD) scorecard for 36-month consumer loans: discrimination, calibration, stability, out-of-time backtesting and a benchmark against the lender's own grade. The model was built by the author as a portfolio exercise and is not a production model.

## 2. Data

Population: 36-month loans with a final outcome. Target `bad` = 1 for `Charged Off` or `Default`, 0 for `Fully Paid`; loans that are still open are excluded. Splits follow the issue date: train 2012-2013, validation 2014, out-of-time test 2015.

{md_table(split_rows, [("split", "Split", str), ("n", "Loans", num), ("bads", "Bad loans", num), ("bad_rate", "Bad rate", pct)])}
## 3. Methodology

- **Champion:** optimal binning with weight of evidence, selection by information value (IV >= 0.02) and a correlation filter (|r| <= 0.70), logistic regression on WoE, scaled to points (base 600, 20 points to double the odds).
- **Challenger:** LightGBM with early stopping and a small grid chosen on the validation split.
- **No leakage by construction:** feature allowlist, every statistic fitted on the training split, validation used only for tuning and the cut-off choice, test set read once after the model was frozen.

## 4. Discrimination and ranking

{md_table(_metric_rows(m), [("model", "Model", str), ("split", "Split", str), ("auc", "AUC", f3), ("gini", "Gini", f3), ("ks", "KS", f3)])}
Train-to-validation AUC gap {f3(val["gaps"]["train_valid_auc_gap"])}; validation-to-test AUC gap {f3(val["gaps"]["valid_test_auc_gap"])}.

## 5. Calibration

Out-of-time test, equal-count bins of the scorecard PD.

{md_table(t.get("calibration_scorecard_test", []), [("bin", "Bin", str), ("n", "Loans", num), ("mean_pd", "Mean predicted PD", pct), ("bad_rate", "Observed bad rate", pct)])}
## 6. Stability (PSI)

Score PSI against the training population: maximum {f3(mon["score_psi_max"])} ({mon["score_psi_status"]}). Rule: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 retrain.

{md_table(t.get("psi_score_by_period", []), [("period", "Issue quarter", str), ("psi", "Score PSI", f3), ("status", "Status", str)])}
{md_table(t.get("performance_by_quarter", []), [("period", "Issue quarter", str), ("n", "Loans", num), ("auc", "AUC", f3), ("ks", "KS", f3)])}
## 7. Backtesting by vintage

{md_table(t.get("backtest_scorecard", []), [("year", "Issue year", str), ("n", "Loans", num), ("predicted_pd", "Predicted PD", pct), ("actual_bad_rate", "Actual bad rate", pct)])}
## 8. Benchmark vs Lending Club grade

On the out-of-time test the scorecard reaches AUC {f3(val["benchmark"]["auc_model"])} against {f3(val["benchmark"]["auc_grade"])} for the lender's own grade (A = lowest risk). The grade is not a model input.

## 9. Champion vs challenger and explainability

Test AUC: scorecard {f3(sc_test["auc"])}, LightGBM {f3(lg_test["auc"])}. The scorecard is explainable per variable and bin (`reports/scorecard_points.csv`); the challenger is explained with SHAP.

{md_table(t.get("shap_top", []), [("feature", "Feature (SHAP)", str), ("mean_abs_shap", "Mean |SHAP|", f3)])}
{md_table(t.get("iv_top", []), [("feature", "Feature (IV)", str), ("iv", "Information value", f3)])}
## 10. Leakage controls

{md_table(gate_rows, [("name", "Gate", str), ("result", "Result", str), ("value", "Value", f3), ("threshold", "Threshold", str), ("detail", "Detail", str)])}
## 11. Limitations

- US data: the model is trained on US peer-to-peer loans, not Indonesian banking data; the levels of risk do not transfer.
- Selection bias and no reject inference: only approved and funded loans are observed.
- Only 36-month loans are used; 60-month loans are not fully observed in the file.
- LGD is empirical and simple (recoveries over funded amount); principal repaid before default is ignored, which overstates loss.
- Monitoring and the cut-off strategy are short versions; no automated retraining, pricing or profit optimisation.
- A fair lending analysis was not performed; geographic variables were excluded for that reason.
- The test-access log covers one session; not tuning on test results is a discipline of the author, not a technical guarantee.

## 12. Conclusion and recommendations

The scorecard keeps its ranking power out of time (test AUC {f3(sc_test["auc"])}, Gini {f3(sc_test["gini"])}, KS {f3(sc_test["ks"])}) and is stable (score PSI {f3(mon["score_psi_max"])}). Recommended cut-off {strat["cutoff"]:.0f} points: approval rate {pct(strat["approval_rate"])} with a bad rate of {pct(strat["bad_rate_approved"])} among approved loans against {pct(strat["base_bad_rate"])} overall. Retrain when the score PSI exceeds 0.25.

## Appendix

Scorecard points: `reports/scorecard_points.csv`. Candidate model features ({len(CANDIDATE_FEATURES)}): {", ".join(CANDIDATE_FEATURES)}.
"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def render_executive_memo(m: dict, out: Path) -> Path:
    """Write the one-page executive memo."""
    meta, val, strat, mon = m["run_metadata"], m["validation"], m["strategy"], m["monitoring"]
    sc, lg, bench = val["scorecard"]["test"], val["lightgbm"]["test"], val["benchmark"]
    beats = "above" if bench["auc_model"] > bench["auc_grade"] else "below"
    bands = m["tables"].get("bands_test", [])
    band_lines = "\n".join(
        f"- Band {b['band']} (bad rate {pct(b['bad_rate'])}): {band_policy(b['bad_rate'], strat['base_bad_rate'])}"
        for b in bands
    )
    text = f"""# Executive Memo: Credit Risk Scorecard

{_banner(m)}*Portfolio project on public US Lending Club loans; out-of-time test = 2015 issues. {meta["date"]}.*

## Findings

- The scorecard separates good from bad loans out of time: test AUC {f3(sc["auc"])}, Gini {f3(sc["gini"])}, KS {f3(sc["ks"])}. The LightGBM challenger reaches AUC {f3(lg["auc"])}.
- It sits {beats} the lender's own grade (AUC {f3(bench["auc_grade"])}).
- Stability: score PSI peaks at {f3(mon["score_psi_max"])} ({mon["score_psi_status"]}).

## Business impact

- At a cut-off of {strat["cutoff"]:.0f} points we approve {pct(strat["approval_rate"])} of applicants; the bad rate among approved loans is {pct(strat["bad_rate_approved"])} against {pct(strat["base_bad_rate"])} for all applicants.
- Expected loss is {pct(strat["expected_loss_rate"])} of approved exposure (LGD {pct(strat["lgd"])}); realised loss was {pct(strat["actual_loss_rate"])}.

## Recommendation

- Adopt a cut-off of {strat["cutoff"]:.0f} points, chosen on validation data.
{band_lines}
- Retrain when the score PSI exceeds 0.25.

*Caveat: US data, approved loans only, simple LGD; not a production model.*
"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def fill_readme_results(text: str, m: dict) -> str:
    """Replace the block between the RESULTS markers with the current headline results."""
    pattern = re.compile(r"(<!-- RESULTS:START -->\n).*?(<!-- RESULTS:END -->)", re.S)
    if not pattern.search(text):
        raise ValueError("README is missing the <!-- RESULTS:START --> / <!-- RESULTS:END --> markers")
    val, strat = m["validation"], m["strategy"]
    rows = [
        {"model": "Scorecard (champion)", **val["scorecard"]["test"]},
        {"model": "LightGBM (challenger)", **val["lightgbm"]["test"]},
    ]
    block = (
        f"{_banner(m)}Out-of-time test (loans issued in 2015, run {m['run_metadata']['date']}):\n\n"
        + md_table(
            rows, [("model", "Model", str), ("auc", "AUC", f3), ("gini", "Gini", f3), ("ks", "KS", f3)]
        )
        + f"\nLending Club grade benchmark AUC: {f3(val['benchmark']['auc_grade'])}. Recommended cut-off "
        f"{strat['cutoff']:.0f} points: approval {pct(strat['approval_rate'])}, approved bad rate "
        f"{pct(strat['bad_rate_approved'])} vs {pct(strat['base_bad_rate'])} overall.\n"
    )
    return pattern.sub(lambda mo: mo.group(1) + block + mo.group(2), text)
