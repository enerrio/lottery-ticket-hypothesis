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
