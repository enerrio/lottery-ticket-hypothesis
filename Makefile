RUFF := .venv/bin/ruff
TY := .venv/bin/ty
PYTEST := .venv/bin/pytest
PYTHON := .venv/bin/python

####################
## Infrastructure ##
####################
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

#######################
## MNIST experiments ##
#######################
run-mnist:
	$(PYTHON) scripts/train.py --config configs/mnist_mlp.yaml

run-experiments-mnist:
	$(PYTHON) scripts/evaluate.py --config configs/experiments/evaluate.yaml

run-plots-mnist:
	$(PYTHON) scripts/make_plots.py --results-dir outputs/mnist/mlp/experiments --output-dir outputs/mnist/mlp/plots

run-lth-mnist: run-mnist run-experiments-mnist run-plots-mnist

##########################
## CIFAR-10 experiments ##
##########################

# Train dense baselines (saves rewind checkpoints at each k)
run-cifar10-conv2:
	$(PYTHON) scripts/train.py --config configs/cifar10_conv2.yaml

run-cifar10-conv4:
	$(PYTHON) scripts/train.py --config configs/cifar10_conv4.yaml

run-cifar10-conv6:
	$(PYTHON) scripts/train.py --config configs/cifar10_conv6.yaml

run-cifar10: run-cifar10-conv2 run-cifar10-conv4 run-cifar10-conv6

# Pruning + rewinding experiments
run-experiments-cifar10-conv2:
	$(PYTHON) scripts/evaluate.py --config configs/experiments/evaluate_cifar10_conv2.yaml

run-experiments-cifar10-conv4:
	$(PYTHON) scripts/evaluate.py --config configs/experiments/evaluate_cifar10_conv4.yaml

run-experiments-cifar10-conv6:
	$(PYTHON) scripts/evaluate.py --config configs/experiments/evaluate_cifar10_conv6.yaml

# Plots
run-plots-cifar10-conv2:
	$(PYTHON) scripts/make_plots.py --results-dir outputs/cifar10/conv2/experiments --output-dir outputs/cifar10/conv2/plots

run-plots-cifar10-conv4:
	$(PYTHON) scripts/make_plots.py --results-dir outputs/cifar10/conv4/experiments --output-dir outputs/cifar10/conv4/plots

run-plots-cifar10-conv6:
	$(PYTHON) scripts/make_plots.py --results-dir outputs/cifar10/conv6/experiments --output-dir outputs/cifar10/conv6/plots

# Full pipeline: train → experiment → plot
run-lth-cifar10-conv2: run-cifar10-conv2 run-experiments-cifar10-conv2 run-plots-cifar10-conv2

run-lth-cifar10-conv4: run-cifar10-conv4 run-experiments-cifar10-conv4 run-plots-cifar10-conv4

run-lth-cifar10-conv6: run-cifar10-conv6 run-experiments-cifar10-conv6 run-plots-cifar10-conv6

run-lth-cifar10: run-lth-cifar10-conv2 run-lth-cifar10-conv4 run-lth-cifar10-conv6
