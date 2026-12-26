import json
import re
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"


def _cells(name):
    return json.loads((NB / name).read_text())["cells"]


def _source(cell):
    return "".join(cell["source"])


def _make_calls(name):
    calls = []
    for c in _cells(name):
        if c["cell_type"] == "code":
            calls += re.findall(r'run\("make ([^"]+)"\)', _source(c))
    return " ".join(calls).split()


def test_runner_notebook_stage_order():
    order = _make_calls("00_kaggle_run.ipynb")
    for a, b in [
        ("data", "features"),
        ("features", "train"),
        ("train", "leakage"),
        ("leakage", "freeze"),
        ("freeze", "evaluate"),
        ("evaluate", "monitor"),
        ("monitor", "report"),
        ("report", "package"),
    ]:
        assert order.index(a) < order.index(b), f"{a} must come before {b}"
    assert order.count("evaluate") == 1 and order.count("freeze") == 1


def test_runner_never_reads_the_test_set_directly():
    text = " ".join(_source(c) for c in _cells("00_kaggle_run.ipynb"))
    assert "get_test" not in text and "include_test" not in text


def test_runner_has_one_user_parameter_and_a_guard():
    text = " ".join(_source(c) for c in _cells("00_kaggle_run.ipynb"))
    assert text.count("REPO_URL =") == 1 and "<your-username>" in text and "assert" in text


def test_modelling_notebooks_do_not_touch_the_test_set():
    for name in ("01_eda.ipynb", "02_modeling.ipynb"):
        text = " ".join(_source(c) for c in _cells(name))
        assert "get_test" not in text and "include_test" not in text


def test_analysis_notebooks_exist_with_title_and_conclusion():
    for name in ("01_eda.ipynb", "02_modeling.ipynb", "03_validation.ipynb", "04_monitoring_strategy.ipynb"):
        cells = _cells(name)
        assert cells[0]["cell_type"] == "markdown" and _source(cells[0]).startswith("# ")
        assert "Conclusion" in _source(cells[-1])
        assert all(not c.get("outputs") for c in cells if c["cell_type"] == "code")


def test_runner_fills_the_readme_before_packaging():
    code = [_source(c) for c in _cells("00_kaggle_run.ipynb") if c["cell_type"] == "code"]
    joined = "\n".join(code)
    assert 'run("python -m scripts.update_readme")' in joined
    assert joined.index("scripts.update_readme") < joined.index('run("make package")')
