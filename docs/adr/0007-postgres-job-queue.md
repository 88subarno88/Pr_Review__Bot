# 0007. A Postgres jobs table as the App's queue

**Status:** Accepted, 2026-12-21 (PR #20).

## Context

S16 turns the bot into a GitHub App. GitHub sends a webhook for every PR event
and waits 10 seconds for an answer. A review takes longer than that (9–16 s p95
in S14, minutes with retries). So the receiver has to answer at once and leave
the review to a worker. The queue between them has to:

- survive restarts, so a deploy doesn't lose a review;
- let several workers run without two of them taking the same job;
- retry a failed job later with a growing delay;
- take a job back from a worker that died halfway;
- drop a webhook GitHub delivers twice.

The App also keeps state that outlives a job: the last reviewed commit of each
PR, a cache of reviewed hunks, and what each repo has spent (for its budget
caps). S17 adds a feedback table.

## Decision

1. **One Postgres database holds the queue and the state** (`app/schema.sql`).
2. **The queue is a `jobs` table.** The webhook's delivery id is `UNIQUE`, and
   the insert is `ON CONFLICT DO NOTHING`, so a redelivery queues nothing.
3. **A worker claims a job** with one `UPDATE … WHERE id = (SELECT … FOR UPDATE
   SKIP LOCKED LIMIT 1)`. Concurrent workers skip rows that another worker has
   locked, so no two claim the same job. The claim sets `run_after` to a
   10-minute lease. A job still `running` after its lease is claimed again, so
   a job whose worker died isn't lost.
4. **Retries** put the job back as `queued` with `run_after` in the future. The
   delay is the rate-limit reset for GitHub's rate limits, and 30 s doubling up
   to 30 min for other errors. After 5 attempts the job is `failed`.
5. **The worker skips work that isn't needed.** A job for a commit that is no
   longer the PR's head is `superseded`, since the newer push has its own job.
   A job for a commit already reviewed is skipped too (a second delivery for
   the same push).
6. `MemoryStore` behaves the same in one process. It is used by the unit tests
   and by `python -m app serve` without a database. The same store tests run
   against both stores (Postgres in CI, and locally with `make test-pg`).

## Alternatives

- **Redis with RQ or Celery.** It's a second service to run, and jobs are lost
  on a restart unless Redis persistence is set up. The App's state would still
  need a database, so it would mean two stores.
- **A hosted queue (SQS, Cloud Tasks).** It ties the App to one cloud, and the
  App still needs a database.
- **No queue: review inside the webhook handler.** GitHub would time out and
  redeliver, and a crash would lose the review.

## Consequences

- One `docker compose up` runs the whole App: api, worker and Postgres.
- Polling: an idle worker queries once every 2 seconds. That's fine at this
  scale. `LISTEN/NOTIFY` would remove it if needed.
- Two pushes in quick succession can be reviewed by two workers at once. The
  older one finds its commit superseded only if it checks after the newer push
  arrives, so both may post. Repeated findings are still skipped by S15's
  fingerprints, but a per-PR lock is the fix if it happens in practice.
- Budget caps are checked before a review, so one review can go past a cap by
  its own cost.
