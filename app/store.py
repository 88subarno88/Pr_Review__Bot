"""The App's state: the job queue, what was reviewed, the hunk cache and spend.

`PgStore` is the real one (Postgres, ADR 0007). `MemoryStore` behaves the same in
one process, for tests and for trying the service without a database; the same
tests run against both (tests/test_app_store.py, Postgres when `PG_TEST_URL` is set).
"""

import json
import threading
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")
LEASE = timedelta(minutes=10)  # longer than any review; a dead worker's job is retried after it
MAX_ATTEMPTS = 5


@dataclass(frozen=True)
class NewJob:
    delivery_id: str
    installation_id: int
    repo: str
    pr_number: int
    head_sha: str


@dataclass(frozen=True)
class Job(NewJob):
    id: int = 0
    status: str = "queued"
    attempts: int = 0
    run_after: datetime | None = None
    received_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    detail: dict | None = None


def now() -> datetime:
    return datetime.now(UTC)


def start_of_day(t: datetime) -> datetime:
    return t.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


@dataclass
class MemoryStore:
    clock: object = now
    jobs: dict[int, Job] = field(default_factory=dict)
    reviewed: dict[tuple[str, int], str] = field(default_factory=dict)
    cache: dict[str, list] = field(default_factory=dict)
    spending: list[tuple[str, int, float, datetime]] = field(default_factory=list)

    def __post_init__(self):
        self._lock = threading.Lock()

    def migrate(self) -> None:
        pass

    def enqueue(self, job: NewJob) -> bool:
        """Queue a job; False if its delivery is already queued (a redelivery)."""
        with self._lock:
            if any(j.delivery_id == job.delivery_id for j in self.jobs.values()):
                return False
            t, new_id = self.clock(), len(self.jobs) + 1
            self.jobs[new_id] = Job(**vars(job), id=new_id, run_after=t, received_at=t)
            return True

    def claim(self, lease: timedelta = LEASE) -> Job | None:
        """The oldest ready job, marked running until `lease` from now. A running
        job whose lease ran out is ready again."""
        with self._lock:
            t = self.clock()
            ready = [
                j
                for j in self.jobs.values()
                if j.status in ("queued", "running") and j.run_after <= t
            ]
            if not ready:
                return None
            job = min(ready, key=lambda j: (j.run_after, j.id))
            job = replace(
                job, status="running", attempts=job.attempts + 1, started_at=t, run_after=t + lease
            )
            self.jobs[job.id] = job
            return job

    def finish(self, job_id: int, status: str, detail: dict | None = None) -> None:
        with self._lock:
            j = self.jobs[job_id]
            self.jobs[job_id] = replace(j, status=status, finished_at=self.clock(), detail=detail)

    def retry(self, job_id: int, error: str, delay: timedelta) -> bool:
        """Queue the job again after `delay`, or fail it after MAX_ATTEMPTS. True if
        it will run again."""
        with self._lock:
            j, t = self.jobs[job_id], self.clock()
            again = j.attempts < MAX_ATTEMPTS
            status = "queued" if again else "failed"
            self.jobs[job_id] = replace(
                j, status=status, error=error, run_after=t + delay, finished_at=None if again else t
            )
            return again

    def last_reviewed(self, repo: str, pr_number: int) -> str | None:
        return self.reviewed.get((repo, pr_number))

    def mark_reviewed(self, repo: str, pr_number: int, head_sha: str) -> None:
        self.reviewed[(repo, pr_number)] = head_sha

    def cache_get(self, keys: list[str]) -> dict[str, list]:
        return {k: self.cache[k] for k in keys if k in self.cache}

    def cache_put(self, entries: dict[str, list]) -> None:
        for key, findings in entries.items():
            self.cache.setdefault(key, findings)

    def add_spend(self, repo: str, pr_number: int, cost_usd: float) -> None:
        self.spending.append((repo, pr_number, cost_usd, self.clock()))

    def spent(self, repo: str, pr_number: int | None = None) -> float:
        """What `repo` spent today (UTC), or on `pr_number` ever."""
        day = start_of_day(self.clock())
        return sum(
            c
            for r, n, c, at in self.spending
            if r == repo and (n == pr_number if pr_number is not None else at >= day)
        )

    def finished(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.finished_at is not None]


_JOB_COLUMNS = (
    "id, delivery_id, installation_id, repo, pr_number, head_sha, status, attempts, "
    "run_after, received_at, started_at, finished_at, error, detail"
)


class PgStore:
    """The same interface over Postgres, one short connection per call."""

    def __init__(self, url: str):
        import psycopg

        self.url, self._psycopg = url, psycopg

    def _connect(self):
        from psycopg.rows import dict_row

        return self._psycopg.connect(self.url, autocommit=True, row_factory=dict_row)

    def _run(self, sql: str, params=(), fetch: str | None = None):
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            if fetch == "one":
                return cur.fetchone()
            if fetch == "all":
                return cur.fetchall()
            return cur.rowcount

    def migrate(self) -> None:
        with self._connect() as conn:
            conn.execute(SCHEMA.read_text())

    def enqueue(self, job: NewJob) -> bool:
        return (
            self._run(
                "INSERT INTO jobs (delivery_id, installation_id, repo, pr_number, head_sha) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (delivery_id) DO NOTHING",
                (job.delivery_id, job.installation_id, job.repo, job.pr_number, job.head_sha),
            )
            == 1
        )

    def claim(self, lease: timedelta = LEASE) -> Job | None:
        row = self._run(
            f"""
            UPDATE jobs SET status = 'running', attempts = attempts + 1,
                started_at = now(), run_after = now() + %s
            WHERE id = (
                SELECT id FROM jobs
                WHERE status IN ('queued', 'running') AND run_after <= now()
                ORDER BY run_after, id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING {_JOB_COLUMNS}""",
            (lease,),
            fetch="one",
        )
        return Job(**row) if row else None

    def finish(self, job_id: int, status: str, detail: dict | None = None) -> None:
        self._run(
            "UPDATE jobs SET status = %s, finished_at = now(), detail = %s WHERE id = %s",
            (status, json.dumps(detail) if detail is not None else None, job_id),
        )

    def retry(self, job_id: int, error: str, delay: timedelta) -> bool:
        row = self._run(
            """
            UPDATE jobs SET
                status = CASE WHEN attempts < %(max)s THEN 'queued' ELSE 'failed' END,
                error = %(error)s, run_after = now() + %(delay)s,
                finished_at = CASE WHEN attempts < %(max)s THEN NULL ELSE now() END
            WHERE id = %(id)s RETURNING status""",
            {"max": MAX_ATTEMPTS, "error": error, "delay": delay, "id": job_id},
            fetch="one",
        )
        return row["status"] == "queued"

    def last_reviewed(self, repo: str, pr_number: int) -> str | None:
        row = self._run(
            "SELECT head_sha FROM reviewed WHERE repo = %s AND pr_number = %s",
            (repo, pr_number),
            fetch="one",
        )
        return row["head_sha"] if row else None

    def mark_reviewed(self, repo: str, pr_number: int, head_sha: str) -> None:
        self._run(
            "INSERT INTO reviewed (repo, pr_number, head_sha) VALUES (%s, %s, %s) "
            "ON CONFLICT (repo, pr_number) DO UPDATE SET head_sha = EXCLUDED.head_sha, "
            "reviewed_at = now()",
            (repo, pr_number, head_sha),
        )

    def cache_get(self, keys: list[str]) -> dict[str, list]:
        if not keys:
            return {}
        rows = self._run(
            "SELECT key, findings FROM hunk_cache WHERE key = ANY(%s)", (keys,), fetch="all"
        )
        return {r["key"]: r["findings"] for r in rows}

    def cache_put(self, entries: dict[str, list]) -> None:
        with self._connect() as conn:
            for key, findings in entries.items():
                conn.execute(
                    "INSERT INTO hunk_cache (key, findings) VALUES (%s, %s) "
                    "ON CONFLICT (key) DO NOTHING",
                    (key, json.dumps(findings)),
                )

    def add_spend(self, repo: str, pr_number: int, cost_usd: float) -> None:
        self._run(
            "INSERT INTO spend (repo, pr_number, cost_usd) VALUES (%s, %s, %s)",
            (repo, pr_number, cost_usd),
        )

    def spent(self, repo: str, pr_number: int | None = None) -> float:
        if pr_number is not None:
            where, params = "repo = %s AND pr_number = %s", (repo, pr_number)
        else:
            where = (
                "repo = %s AND at >= date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'"
            )
            params = (repo,)
        row = self._run(
            f"SELECT coalesce(sum(cost_usd), 0) AS total FROM spend WHERE {where}",
            params,
            fetch="one",
        )
        return float(row["total"])

    def finished(self) -> list[Job]:
        rows = self._run(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE finished_at IS NOT NULL", fetch="all"
        )
        return [Job(**r) for r in rows]
