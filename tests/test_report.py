import re

import pytest

from src.report import band_policy, fill_readme_results, render_executive_memo, render_validation_report

SECTIONS = [
    "Purpose and scope",
    "Data",
    "Methodology",
    "Discrimination and ranking",
    "Calibration",
    "Stability (PSI)",
    "Backtesting by vintage",
    "Benchmark vs Lending Club grade",
    "Champion vs challenger and explainability",
    "Leakage controls",
    "Limitations",
    "Conclusion and recommendations",
    "Appendix",
]


def _floats(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _floats(v)
    elif isinstance(obj, float):
        yield obj


def test_every_validation_metric_value_appears_in_the_report(sample_metrics, tmp_path):
    text = render_validation_report(sample_metrics, tmp_path / "r.md").read_text()
    missing = [f"{v:.3f}" for v in _floats(sample_metrics["validation"]) if f"{v:.3f}" not in text]
    assert missing == []


def test_report_has_all_sections_in_order_with_limitations(sample_metrics, tmp_path):
    text = render_validation_report(sample_metrics, tmp_path / "r.md").read_text()
    heads = re.findall(r"^## (?:\d+\. )?(.+)$", text, flags=re.M)
    assert heads == SECTIONS
    assert "## 11. Limitations" in text


def test_limitations_name_the_us_data_selection_bias_and_short_versions(sample_metrics, tmp_path):
    text = render_validation_report(sample_metrics, tmp_path / "r.md").read_text()
    limits = text.split("## 11. Limitations")[1].split("## 12.")[0].lower()
    for phrase in ("us data", "reject inference", "36-month", "lgd", "monitoring", "fair lending"):
        assert phrase in limits


def test_report_lists_each_leakage_gate_with_value_and_threshold(sample_metrics, tmp_path):
    text = render_validation_report(sample_metrics, tmp_path / "r.md").read_text()
    assert "L1 allowlist" in text and "L5 single-feature AUC" in text and "<= 0.7" in text


def test_report_marks_a_smoke_run_clearly(sample_metrics, tmp_path):
    sample_metrics["run_metadata"]["smoke"] = True
    text = render_validation_report(sample_metrics, tmp_path / "r.md").read_text()
    assert "synthetic" in text.lower().split("## 1.")[0]


def test_memo_is_short_has_sections_and_uses_metric_numbers(sample_metrics, tmp_path):
    text = render_executive_memo(sample_metrics, tmp_path / "m.md").read_text()
    assert len(text.split()) <= 400
    for head in ("Findings", "Business impact", "Recommendation"):
        assert f"## {head}" in text
    assert "601" in text and "64.0%" in text and "0.688" in text
    assert "Stability: score PSI" in text


def test_band_policy_follows_bad_rate_relative_to_portfolio():
    assert band_policy(0.30, 0.15).startswith("Decline")
    assert band_policy(0.16, 0.15).startswith("Manual review")
    assert band_policy(0.11, 0.15).startswith("Approve")
    assert "fast" in band_policy(0.04, 0.15).lower()


def test_update_readme_replaces_only_the_results_block(sample_metrics):
    text = "# T\nintro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nouter\n"
    out = fill_readme_results(text, sample_metrics)
    assert (
        "old" not in out and out.startswith("# T\nintro\n<!-- RESULTS:START -->") and out.endswith("outer\n")
    )
    assert "0.688" in out and "0.692" in out and "601" in out


def test_update_readme_requires_markers(sample_metrics):
    with pytest.raises(ValueError, match="RESULTS:START"):
        fill_readme_results("no markers", sample_metrics)
