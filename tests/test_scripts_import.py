import importlib

import pytest

STAGES = [
    "build_data",
    "build_features",
    "train",
    "run_leakage_checks",
    "freeze",
    "final_evaluation",
    "monitor",
    "strategy",
    "build_report",
    "update_readme",
    "package_results",
    "make_synthetic_csv",
    "smoke",
]


@pytest.mark.parametrize("stage", STAGES)
def test_every_pipeline_stage_is_importable_and_has_main(stage):
    module = importlib.import_module(f"scripts.{stage}")
    assert callable(module.main)
