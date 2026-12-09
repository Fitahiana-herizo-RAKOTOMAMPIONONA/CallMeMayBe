GOINFRE := /goinfre/$(USER)

export UV_CACHE_DIR := $(GOINFRE)/.cache/uv
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv

export HF_HOME := $(GOINFRE)/.cache/huggingface
export HF_HUB_CACHE := $(HF_HOME)/hub
export TRANSFORMERS_CACHE := $(HF_HOME)/hub

.PHONY: install run debug clean lint

install:
	mkdir -p "$(UV_CACHE_DIR)" "$(HF_HUB_CACHE)"
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

fclean: clean
	rm -rf .venv
	rm -rf data/output/*

lint:
	flake8 .
	mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
