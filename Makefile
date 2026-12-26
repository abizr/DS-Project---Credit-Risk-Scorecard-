PY ?= python
.PHONY: setup data features train leakage freeze evaluate monitor report notebooks package test lint smoke all

setup:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m scripts.build_data

features:
	$(PY) -m scripts.build_features

train:
	$(PY) -m scripts.train

# gates L1-L10 on train and validation only; stops with a non-zero exit code if a gate fails
leakage:
	$(PY) -m scripts.run_leakage_checks

# locks the model and the cut-off; the test set cannot be read before this
freeze:
	$(PY) -m scripts.freeze

# run once, after `make freeze`
evaluate:
	$(PY) -m scripts.final_evaluation

monitor:
	$(PY) -m scripts.monitor
	$(PY) -m scripts.strategy

report:
	$(PY) -m scripts.build_report

# executes notebooks 01-04 in place (Kaggle / local, needs the pipeline outputs)
notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_modeling.ipynb \
		notebooks/03_validation.ipynb notebooks/04_monitoring_strategy.ipynb

package:
	$(PY) -m scripts.package_results

test:
	$(PY) -m pytest

lint:
	ruff check src scripts tests
	ruff format --check src scripts tests

smoke:
	$(PY) -m scripts.smoke

all: data features train leakage freeze evaluate monitor report package
