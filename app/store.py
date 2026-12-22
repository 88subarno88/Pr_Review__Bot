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
MIGRATE_LOCK = 7_014_116  # any fixed number; names the migration's advisory lock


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
    finding_rows: list[dict] = field(default_factory=list)
    feedback: dict[tuple[int, str, str], datetime] = field(default_factory=dict)
    meta: dict[str, datetime] = field(default_factory=dict)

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

    # Findings and feedback (S17)

    def add_findings(self, rows: list[dict]) -> list[int]:
        with self._lock:
            ids = []
            for row in rows:
                new_id = len(self.finding_rows) + 1
                self.finding_rows.append({**row, "id": new_id, "posted_at": self.clock()})
                ids.append(new_id)
            return ids

    def finding_for_comment(self, comment_id: int) -> int | None:
        return next((r["id"] for r in self.finding_rows if r["comment_id"] == comment_id), None)

    def add_feedback(self, finding_id: int, kind: str, actor: str) -> bool:
        """Record one person's feedback; False if they already gave this kind."""
        with self._lock:
            key = (finding_id, kind, actor)
            if key in self.feedback:
                return False
            self.feedback[key] = self.clock()
            return True

    def remove_feedback(self, finding_id: int, kind: str, actor: str | None = None) -> None:
        with self._lock:
            for key in [k for k in self.feedback if k[:2] == (finding_id, kind)]:
                if actor is None or key[2] == actor:
                    del self.feedback[key]

    def recent_findings(self, since: datetime, limit: int = 200) -> list[dict]:
        """Posted inline since `since`, newest first: the ones the sweep checks."""
        rows = [r for r in self.finding_rows if r["comment_id"] and r["posted_at"] >= since]
        return sorted(rows, key=lambda r: r["posted_at"], reverse=True)[:limit]

    def due(self, key: str, every: timedelta) -> bool:
        """True, and the time noted, if `key` last ran `every` ago or more (or never)."""
        with self._lock:
            t = self.clock()
            if key in self.meta and self.meta[key] > t - every:
                return False
            self.meta[key] = t
            return True

    def report_rows(self) -> dict[str, list[dict]]:
        """Everything the dashboard reads."""
        return {
            "findings": [dict(r) for r in self.finding_rows],
            "feedback": [
                {"finding_id": f, "kind": k, "actor": a, "at": at}
                for (f, k, a), at in self.feedback.items()
            ],
            "spend": [
                {"repo": r, "pr_number": n, "cost_usd": c, "at": at}
                for r, n, c, at in self.spending
            ],
            "jobs": [vars(j) for j in self.finished()],
        }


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
        # The api and the worker both migrate at startup; CREATE ... IF NOT EXISTS
        # isn't safe run twice at once, so one waits for the other.
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATE_LOCK,))
            try:
                conn.execute(SCHEMA.read_text())
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATE_LOCK,))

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

    # Findings and feedback (S17)

    _FINDING_COLUMNS = (
        "review_id, installation_id, repo, pr_number, head_sha, path, line, category, "
        "severity, fingerprint, claim, suggestion, comment_id, prompt_version, model, pipeline"
    )

    def add_findings(self, rows: list[dict]) -> list[int]:
        columns = self._FINDING_COLUMNS.split(", ")
        placeholders = ", ".join(["%s"] * len(columns))
        ids = []
        with self._connect() as conn:
            for row in rows:
                values = [json.dumps(row[c]) if c == "pipeline" else row.get(c) for c in columns]
                cur = conn.execute(
                    f"INSERT INTO findings ({self._FINDING_COLUMNS}) VALUES ({placeholders}) "
                    "RETURNING id",
                    values,
                )
                ids.append(cur.fetchone()["id"])
        return ids

    def finding_for_comment(self, comment_id: int) -> int | None:
        row = self._run("SELECT id FROM findings WHERE comment_id = %s", (comment_id,), fetch="one")
        return row["id"] if row else None

    def add_feedback(self, finding_id: int, kind: str, actor: str) -> bool:
        return (
            self._run(
                "INSERT INTO feedback (finding_id, kind, actor) VALUES (%s, %s, %s) "
                "ON CONFLICT DO NOTHING",
                (finding_id, kind, actor),
            )
            == 1
        )

    def remove_feedback(self, finding_id: int, kind: str, actor: str | None = None) -> None:
        if actor is None:
            self._run(
                "DELETE FROM feedback WHERE finding_id = %s AND kind = %s", (finding_id, kind)
            )
        else:
            self._run(
                "DELETE FROM feedback WHERE finding_id = %s AND kind = %s AND actor = %s",
                (finding_id, kind, actor),
            )

    def recent_findings(self, since: datetime, limit: int = 200) -> list[dict]:
        return self._run(
            f"SELECT id, posted_at, {self._FINDING_COLUMNS} FROM findings "
            "WHERE comment_id IS NOT NULL AND posted_at >= %s ORDER BY posted_at DESC LIMIT %s",
            (since, limit),
            fetch="all",
        )

    def due(self, key: str, every: timedelta) -> bool:
        row = self._run(
            """
            INSERT INTO meta (key, at) VALUES (%(key)s, now())
            ON CONFLICT (key) DO UPDATE SET at = now() WHERE meta.at <= now() - %(every)s
            RETURNING key""",
            {"key": key, "every": every},
            fetch="one",
        )
        return row is not None

    def report_rows(self) -> dict[str, list[dict]]:
        return {
            "findings": self._run(
                f"SELECT id, posted_at, {self._FINDING_COLUMNS} FROM findings", fetch="all"
            ),
            "feedback": self._run("SELECT finding_id, kind, actor, at FROM feedback", fetch="all"),
            "spend": self._run("SELECT repo, pr_number, cost_usd, at FROM spend", fetch="all"),
            "jobs": [vars(j) for j in self.finished()],
        }
