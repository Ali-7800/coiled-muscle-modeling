#* Variables
PYTHON := python3
PYTHONPATH := `pwd`
AUTOFLAKE_ARGS := -r --exclude '__init__.py' --keep-pass-after-docstring
#* Installation
.PHONY: install
install:
	uv sync --no-dev

.PHONY: install-dev-deps
install-dev-deps:
	uv sync

.PHONY: update-deps
update-deps:
	uv sync --upgrade

.PHONY: pre-commit-install
pre-commit-install:
	uv run pre-commit install --allow-missing-config

#* Formatters
.PHONY: black
black:
	uv run black --version
	uv run black --config pyproject.toml coiled_muscle_modeling tests examples

.PHONY: black-check
black-check:
	uv run black --version
	uv run black --diff --check --config pyproject.toml coiled_muscle_modeling tests examples

.PHONY: flake8
flake8:
	uv run flake8 --version
	uv run flake8 coiled_muscle_modeling tests

.PHONY: autoflake-check
autoflake-check:
	uv run autoflake --version
	uv run autoflake $(AUTOFLAKE_ARGS) coiled_muscle_modeling tests examples
	uv run autoflake --check $(AUTOFLAKE_ARGS) coiled_muscle_modeling tests examples

.PHONY: autoflake-format
autoflake-format:
	uv run autoflake --version
	uv run autoflake --in-place $(AUTOFLAKE_ARGS) coiled_muscle_modeling tests examples

.PHONY: format-codestyle
format-codestyle: black flake8

.PHONY: test
test:
	uv run pytest

.PHONY: test_coverage
test_coverage:
	NUMBA_DISABLE_JIT=1 uv run pytest --cov=coiled_muscle_modeling

.PHONY: test_coverage_xml
test_coverage_xml:
	NUMBA_DISABLE_JIT=1 uv run pytest --cov=coiled_muscle_modeling --cov-report=xml

.PHONY: check-codestyle
check-codestyle: black-check flake8 autoflake-check

.PHONY: formatting
formatting: format-codestyle

#* Cleaning
.PHONY: pycache-remove
pycache-remove:
	find . | grep -E "(__pycache__|\.pyc|\.pyo$$)" | xargs rm -rf

.PHONY: dsstore-remove
dsstore-remove:
	find . | grep -E ".DS_Store" | xargs rm -rf

.PHONY: ipynbcheckpoints-remove
ipynbcheckpoints-remove:
	find . | grep -E ".ipynb_checkpoints" | xargs rm -rf

.PHONY: pytestcache-remove
pytestcache-remove:
	find . | grep -E ".pytest_cache" | xargs rm -rf

.PHONY: build-remove
build-remove:
	rm -rf build/

.PHONY: cleanup
cleanup: pycache-remove dsstore-remove ipynbcheckpoints-remove pytestcache-remove

all: format-codestyle cleanup test

ci: check-codestyle
