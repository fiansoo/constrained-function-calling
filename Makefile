.PHONY: install run debug clean lint

FUNCTIONS_DEF ?= data/input/functions_definition.json
INPUT_FILE    ?= data/input/function_calling_tests.json
OUTPUT_FILE   ?= data/output/function_calls.json
MYPY_FLAGS     = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

install:
	uv sync

run:
	uv run python -m src --functions_definition $(FUNCTIONS_DEF) --input $(INPUT_FILE) --output $(OUTPUT_FILE)

debug:
	uv run python -m pdb -m src --functions_definition $(FUNCTIONS_DEF) --input $(INPUT_FILE) --output $(OUTPUT_FILE)

clean:
	rm -rf .venv __pycache__ .pytest_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[cod]" -delete

lint:
	uv run mypy $(MYPY_FLAGS) src
