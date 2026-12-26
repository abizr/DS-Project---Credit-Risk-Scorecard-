import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Packages a notebook image already ships (or dev tools): pinning them inside a running kernel
# either conflicts with the image or silently replaces what the kernel has loaded.
CORE_OR_DEV = {
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "ipykernel",
    "pytest",
    "ruff",
    "nbformat",
    "nbclient",
}


def _names(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", line)
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


def test_kaggle_requirements_only_use_lower_bounds():
    req = _names(ROOT / "requirements-kaggle.txt")
    assert req, "requirements-kaggle.txt is empty"
    assert all("==" not in spec and "~=" not in spec for spec in req.values())


def test_kaggle_requirements_leave_core_and_dev_packages_alone():
    assert not set(_names(ROOT / "requirements-kaggle.txt")) & CORE_OR_DEV


def test_kaggle_requirements_cover_what_the_notebook_image_may_lack():
    assert {"duckdb", "pyspark", "optbinning", "shap", "lightgbm", "nbconvert"} <= set(
        _names(ROOT / "requirements-kaggle.txt")
    )


def test_full_pin_file_is_kept_for_local_reproducibility():
    assert "numpy" in _names(ROOT / "requirements.txt")


def test_runner_installs_from_the_kaggle_file_and_guards_pandas():
    nb = json.loads((ROOT / "notebooks" / "00_kaggle_run.ipynb").read_text())
    setup = next("".join(c["source"]) for c in nb["cells"] if "pip install" in "".join(c["source"]))
    assert "requirements-kaggle.txt" in setup and "-r requirements.txt" not in setup
    assert "pip list" in setup and "pandas" in setup and "assert" in setup
