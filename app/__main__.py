"""`python -m app api|worker|serve|migrate|stats|dashboard`: the GitHub App service (S16).

  api      the webhook receiver (uvicorn, port $PORT or 8080)
  worker   claims and runs review jobs
  serve    both in one process; without DATABASE_URL the queue is in memory
  migrate  creates the tables (idempotent)
  stats    jobs by status and time from webhook to posted review (p50, p95)
  dashboard  cost per PR, p95 latency, findings per PR, acceptance (--out DIR)

Settings come from the environment (.env.example, "GitHub App").
"""

import argparse
import logging
import os
import threading
from collections import Counter
from pathlib import Path

from app.store import MemoryStore, PgStore


def make_store(url: str | None):
    return PgStore(url) if url else MemoryStore()


def github_factory(app_id: str, private_key: str):
    from github import Auth, Github, GithubRetry

    app_auth = Auth.AppAuth(int(app_id), private_key)

    def for_installation(installation_id: int) -> Github:
        # GithubRetry waits out secondary rate limits and retries 5xx with backoff.
        return Github(auth=app_auth.get_installation_auth(installation_id), retry=GithubRetry())

    return for_installation


def backend_factory(env=os.environ):
    from review.backends import make_backend
    from review.guard import guard, parse

    made = {}

    def backends(name: str):
        if name not in made:
            backend = make_backend(env if name == "primary" else {**env, "BACKEND": "local"})
            made[name] = guard(
                backend, parse(env.get("DEFENSES")), getattr(backend, "system_prompt", "")
            )
        return made[name]

    return backends


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return float("nan")
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def stats(store) -> str:
    jobs = store.finished()
    by_status = Counter(j.status for j in jobs)
    done = [
        (j.finished_at - j.received_at).total_seconds()
        for j in jobs
        if j.status == "done" and (j.detail or {}).get("posted")
    ]
    lines = ["jobs: " + (", ".join(f"{n} {s}" for s, n in sorted(by_status.items())) or "none")]
    if done:
        lines.append(
            f"time to review, {len(done)} posted: p50 {percentile(done, 50):.1f} s, "
            f"p95 {percentile(done, 95):.1f} s, max {max(done):.1f} s"
        )
    return "\n".join(lines)


def write_dashboard(store, out: Path) -> None:
    from app import dashboard

    data = dashboard.summarize(store.report_rows())
    out.mkdir(parents=True, exist_ok=True)
    (out / "dashboard.md").write_text(dashboard.markdown(data))
    (out / "dashboard.svg").write_text(dashboard.svg(data))
    print(f"wrote {out}/dashboard.md and dashboard.svg")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app", description=__doc__.split("\n")[0])
    parser.add_argument(
        "command", choices=["api", "worker", "serve", "migrate", "stats", "dashboard"]
    )
    parser.add_argument("--out", default="docs/dashboard", help="dashboard: where to write")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    url = os.environ.get("DATABASE_URL")

    if args.command == "migrate":
        PgStore(url).migrate() if url else print("No DATABASE_URL: nothing to migrate.")
        return
    if args.command in ("stats", "dashboard"):
        if not url:
            raise SystemExit(f"Error: {args.command} reads the database; set DATABASE_URL.")
        if args.command == "stats":
            print(stats(PgStore(url)))
        else:
            write_dashboard(PgStore(url), Path(args.out))
        return

    from app.config import Settings
    from review import obs

    settings = Settings.from_env()
    obs.setup(f"pr-reviewer-{args.command}")
    if settings.database_url is None and args.command != "serve":
        raise SystemExit(f"Error: {args.command} needs DATABASE_URL; `serve` can run without it.")
    store = make_store(settings.database_url)
    store.migrate()
    if args.command in ("worker", "serve"):
        from app.worker import Worker

        github_for = github_factory(settings.app_id, settings.private_key)
        worker = Worker(store, github_for, backend_factory(), settings.fallback)
        if args.command == "worker":
            worker.run_forever()
            return
        threading.Thread(target=worker.run_forever, name="worker", daemon=True).start()
        if settings.database_url is None:
            logging.warning("No DATABASE_URL: jobs are kept in memory and lost on restart.")

    import uvicorn

    from app.webhook import create_app

    uvicorn.run(
        create_app(store, settings.webhook_secret),
        host="0.0.0.0",  # noqa: S104 (in a container, behind the host's proxy)
        port=int(os.environ.get("PORT", "8080")),
    )


if __name__ == "__main__":
    main()
