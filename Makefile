SHELL := /bin/bash

# Directories and defaults
CONFIG_DIR := config
CONFIG ?= $(CONFIG_DIR)/train.yaml
SRC_DIR := house_prices_mlops
OUTPUT_DIR := outputs
MODEL_DIR := $(OUTPUT_DIR)/models
LOG_DIR := $(OUTPUT_DIR)/logs
TEST_DIR := tests

# Python
PY := python3

.PHONY: train test lint format clean help

train:
	@echo "Starting training with config: $(CONFIG)"
	@mkdir -p $(MODEL_DIR) $(LOG_DIR)
	@LOG_FILE=$(LOG_DIR)/train-$(shell date +%Y%m%d-%H%M%S).log; \
	( export PYTHONPATH=$(CURDIR); \
	  $(PY) -m $(SRC_DIR).train --config $(CONFIG) --output-dir $(MODEL_DIR) 2>&1 | tee $$LOG_FILE ); \
	echo "Training finished. Log: $$LOG_FILE"

test:
	@echo "Running tests..."
	@PYTHONPATH=$(CURDIR):$$PYTHONPATH pytest -q $(TEST_DIR)

lint:
	@echo "Linting with flake8, isort, and black..."
	@flake8 $(SRC_DIR) $(TEST_DIR)
	@isort $(SRC_DIR) $(TEST_DIR)
	@black --check $(SRC_DIR) $(TEST_DIR)

format:
	@echo "Formatting with black and isort..."
	@black $(SRC_DIR) $(TEST_DIR)
	@isort $(SRC_DIR) $(TEST_DIR)

clean:
	@echo "Cleaning artifacts..."
	@rm -rf $(OUTPUT_DIR) __pycache__ **/__pycache__ *.pyc

help:
	@echo "Available targets:"
	@echo "  train  - Train the model using the config at $(CONFIG)"
	@echo "  test   - Run tests (pytest)"
	@echo "  lint   - Run code linters (flake8, isort, black --check)"
	@echo "  format - Auto-format code (Black + isort)"
	@echo "  clean  - Remove artifacts"