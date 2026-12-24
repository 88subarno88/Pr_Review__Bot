# The GitHub App service (S16): one image for the api and the worker.
#   docker compose up            api, worker and Postgres
#   docker compose --profile local up   ... and Ollama for the budget fallback
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1

WORKDIR /srv
# Dependencies first, so a code change doesn't reinstall them.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --group app --group analyzers --no-install-project

COPY review review
COPY app app
COPY prompts prompts
COPY eval/prices.json eval/prices.json
RUN uv sync --frozen --no-dev --group app --group analyzers

RUN useradd --system --uid 10001 app
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')" || exit 1
CMD ["python", "-m", "app", "api"]
