-- The GitHub App's database (ADR 0007). Applied by `python -m app migrate`; every
-- statement is idempotent.

-- One row per webhook delivery that asked for a review. The delivery id is unique,
-- so a redelivered webhook adds nothing. A worker claims a job with
-- SELECT ... FOR UPDATE SKIP LOCKED and holds it for a lease: a job whose worker
-- died is claimed again when its lease runs out.
CREATE TABLE IF NOT EXISTS jobs (
    id bigserial PRIMARY KEY,
    delivery_id text NOT NULL UNIQUE,
    installation_id bigint NOT NULL,
    repo text NOT NULL,
    pr_number integer NOT NULL,
    head_sha text NOT NULL,
    status text NOT NULL DEFAULT 'queued',  -- queued, running, done, skipped, failed
    attempts integer NOT NULL DEFAULT 0,
    run_after timestamptz NOT NULL DEFAULT now(),  -- not before; for running jobs, the lease end
    received_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    finished_at timestamptz,
    error text,
    detail jsonb
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs (run_after) WHERE status IN ('queued', 'running');

-- The last head commit reviewed on each PR: the next review covers only what changed since.
CREATE TABLE IF NOT EXISTS reviewed (
    repo text NOT NULL,
    pr_number integer NOT NULL,
    head_sha text NOT NULL,
    reviewed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (repo, pr_number)
);

-- Findings per hunk, keyed by the hunk, its file's context, the prompt and the model.
CREATE TABLE IF NOT EXISTS hunk_cache (
    key text PRIMARY KEY,
    findings jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- What each review cost, for the per-PR and per-day caps.
CREATE TABLE IF NOT EXISTS spend (
    repo text NOT NULL,
    pr_number integer NOT NULL,
    cost_usd double precision NOT NULL,
    at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS spend_repo_at ON spend (repo, at);
