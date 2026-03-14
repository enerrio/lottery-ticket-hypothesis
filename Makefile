RUFF := .venv/bin/ruff
TY := .venv/bin/ty
PYTEST := .venv/bin/pytest
PYTHON := .venv/bin/python

install:
	uv sync

lint:
	$(RUFF) check .
	$(RUFF) format --check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

typecheck:
	$(TY) check

test:
	$(PYTEST)

check: lint typecheck test

run-mnist:
	$(PYTHON) scripts/train.py --config configs/mnist_mlp.yaml

run-experiments:
	$(PYTHON) scripts/evaluate.py --config configs/experiments/evaluate.yaml

run-plots:
	$(PYTHON) scripts/make_plots.py --results-dir outputs/experiments --output-dir outputs/plots

run-lth: run-mnist run-experiments run-plots
