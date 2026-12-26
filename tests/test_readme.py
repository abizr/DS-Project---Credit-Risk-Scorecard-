from pathlib import Path

from src.report import fill_readme_results

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_has_results_markers_and_can_be_filled(sample_metrics):
    text = README.read_text()
    assert "<!-- RESULTS:START -->" in text and "<!-- RESULTS:END -->" in text
    filled = fill_readme_results(text, sample_metrics)
    assert "0.688" in filled and filled.count("<!-- RESULTS:START -->") == 1


def test_readme_states_it_is_a_portfolio_project_on_us_data():
    text = README.read_text().lower()
    assert "portfolio project" in text and "us " in text and "not professional experience" in text
    assert "make smoke" in text and "kaggle" in text
