# Developer commands. `make check` must pass before every commit.
# Commands run through uv so they use the locked environment.
RUN ?= uv run --frozen

.PHONY: check lint test format bench

## Lint and unit tests: what CI runs.
check: lint test

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

## Unit tests: offline, no models, no API keys.
test:
	$(RUN) pytest

## Rewrite files to fix formatting and auto-fixable lint findings.
format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

## Rebuild the seeded-bug benchmark from the pinned source repos (~3 min, needs network).
bench:
	$(RUN) python -m bench.build
