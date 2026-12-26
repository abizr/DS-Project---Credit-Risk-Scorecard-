import zipfile

from scripts import package_results


def test_package_contains_reports_readme_executed_notebooks_and_no_row_level_data(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    (tmp_path / "reports" / "figures").mkdir(parents=True)
    (tmp_path / "reports" / "metrics.json").write_text("{}")
    (tmp_path / "reports" / "figures" / "roc.png").write_bytes(b"png")
    (tmp_path / "reports" / "leaked.parquet").write_bytes(b"row-level")
    package_results.main()
    names = set(zipfile.ZipFile(tmp_path / "results.zip").namelist())
    assert {"reports/metrics.json", "reports/figures/roc.png", "README.md", "docs/leakage_audit.md"} <= names
    assert {
        f"notebooks/{n}.ipynb" for n in ("01_eda", "02_modeling", "03_validation", "04_monitoring_strategy")
    } <= names
    assert not any(n.endswith(".parquet") for n in names)
