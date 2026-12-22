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

-- Every finding a review posted (S17), with what produced it: the prompt version,
-- the model and the pipeline settings. comment_id is the GitHub review comment it
-- became; NULL for a finding listed in the review's body.
CREATE TABLE IF NOT EXISTS findings (
    id bigserial PRIMARY KEY,
    review_id text NOT NULL,
    installation_id bigint NOT NULL,
    repo text NOT NULL,
    pr_number integer NOT NULL,
    head_sha text NOT NULL,
    path text NOT NULL,
    line integer NOT NULL,
    category text NOT NULL,
    severity text,
    fingerprint text NOT NULL,
    claim text NOT NULL,
    suggestion text NOT NULL DEFAULT '',
    comment_id bigint UNIQUE,
    prompt_version text NOT NULL,
    model text NOT NULL,
    pipeline jsonb NOT NULL,
    posted_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS findings_pr ON findings (repo, pr_number);

-- What people did with a finding: thumbs_up, thumbs_down (reactions), resolved
-- (the thread), replied, applied (its suggestion is in the code). actor is a hash
-- of the GitHub login, so one person counts once per kind.
CREATE TABLE IF NOT EXISTS feedback (
    finding_id bigint NOT NULL REFERENCES findings (id) ON DELETE CASCADE,
    kind text NOT NULL,
    actor text NOT NULL,
    at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (finding_id, kind, actor)
);

-- When periodic tasks last ran (the feedback sweep).
CREATE TABLE IF NOT EXISTS meta (
    key text PRIMARY KEY,
    at timestamptz NOT NULL
);
