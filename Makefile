install:
	uv sync
	uv sync --directory llm_sdk

run:
	uv run python main.py

debug:
	ls

clean:
	rm -rf .venv
	rm -rf llm_sdk/.venv
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .ruff_cache

lint:
	uv run ruff check .

lint-strict:
	uv run ruff check . --select ALL
