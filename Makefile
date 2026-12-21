# Developer commands. `make check` must pass before every commit.
# Commands run through uv so they use the locked environment.
RUN ?= uv run --frozen

.PHONY: check lint test test-pg format bench eval-smoke baseline reproduce gate

## Lint and unit tests: what CI runs.
check: lint test

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

## Unit tests: offline, no models, no API keys.
test:
	$(RUN) pytest

## The App's store tests against a throwaway Postgres (needs Docker; CI runs them too).
test-pg:
	docker run -d --rm --name prr-test-pg -p 127.0.0.1:55432:5432 \
		-e POSTGRES_USER=test -e POSTGRES_PASSWORD=test -e POSTGRES_DB=test postgres:16
	until docker exec prr-test-pg pg_isready -U test >/dev/null 2>&1; do sleep 1; done; sleep 1
	PG_TEST_URL=postgresql://test:test@127.0.0.1:55432/test $(RUN) pytest tests/test_app_store.py; \
		status=$$?; docker stop prr-test-pg >/dev/null; exit $$status

## Rewrite files to fix formatting and auto-fixable lint findings.
format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

## Rebuild the seeded-bug benchmark from the pinned source repos (~3 min, needs network).
bench:
	$(RUN) python -m bench.build

## Eval smoke test (~2 min, needs Ollama with qwen2.5-coder:3b, pr-reviewer and two judges):
## 10 seeded and 10 real cases through generate, judge (twice) and compare, in eval/smoke.
SMOKE = eval/smoke
JUDGE ?= ollama:qwen2.5:7b
JUDGE2 ?= ollama:qwen2.5:3b
eval-smoke:
	rm -rf $(SMOKE)
	$(RUN) python -m eval.generate --runs-dir $(SMOKE) --run-id seeded-base --system base-3b --suite seeded --limit 10 --allow-dirty
	$(RUN) python -m eval.generate --runs-dir $(SMOKE) --run-id real-base --system base-3b --suite real --limit 10 --allow-dirty
	$(RUN) python -m eval.generate --runs-dir $(SMOKE) --run-id real-tuned --system tuned-v1 --suite real --limit 10 --allow-dirty
	$(RUN) python -m eval.judge --runs-dir $(SMOKE) seeded --run seeded-base --classifier $(JUDGE)
	$(RUN) python -m eval.judge --runs-dir $(SMOKE) pairwise --run real-tuned --against real-base --judge $(JUDGE)
	sha256sum $(SMOKE)/*/outputs.jsonl > $(SMOKE)/outputs.sha256
	$(RUN) python -m eval.judge --runs-dir $(SMOKE) pairwise --run real-tuned --against real-base --judge $(JUDGE2)
	sha256sum --check --quiet $(SMOKE)/outputs.sha256 && echo "second judge: outputs unchanged"
	$(RUN) python -m eval.compare --runs-dir $(SMOKE) --baseline base-3b

## Baseline v1 (S8): all systems x both suites x 3 runs, then judged. Hours; restartable.
## Needs a clean tree, Ollama, and GEMINI_API_KEY for the Gemini systems.
baseline:
	$(RUN) python -m eval.baseline generate
	$(RUN) python -m eval.baseline judge
	$(RUN) python -m eval.baseline compare

## Rebuild the results tables and the gate baseline from the committed runs and check they match.
reproduce:
	$(RUN) python -m eval.compare --baseline base-3b --readme
	$(RUN) python -m eval.gate baseline
	$(RUN) python -m eval.sweep curve
	git diff --exit-code -- README.md eval/results.md eval/gate/baseline.json eval/curve.json eval/curve.md eval/curve.svg && echo "results reproduced"

## The CI eval gate, locally (S10): haiku-pr on the 50 fast seeded cases, about two
## minutes on your Claude plan. Needs `claude` signed in and a clean tree.
GATE_RUNS = eval/gate/runs
gate:
	rm -rf $(GATE_RUNS)
	$(RUN) python -m eval.generate --system haiku-pr --suite seeded --split fast --run-id gate --runs-dir $(GATE_RUNS)
	$(RUN) python -m eval.judge --runs-dir $(GATE_RUNS) seeded --run gate
	$(RUN) python -m eval.gate --runs-dir $(GATE_RUNS) check --run gate
