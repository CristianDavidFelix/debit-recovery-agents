-- Schema for the synthetic credit-union database.
--
-- Conventions:
-- * Money is stored as INTEGER cents (amount_cents), never as REAL:
--   floating point cannot represent 0.10 exactly and rounding errors add up.
-- * Dates are ISO-8601 TEXT ('2026-11-30'), which SQLite compares correctly as strings.
-- * Enumerations are enforced with CHECK constraints so bad data fails at insert time.
-- * PRAGMA foreign_keys must be ON per connection (see db/connection.py).

CREATE TABLE cooperatives (
    cooperative_id INTEGER PRIMARY KEY,
    name           TEXT NOT NULL UNIQUE
);

CREATE TABLE members (
    member_id                 TEXT PRIMARY KEY,               -- e.g. 'M0001'
    cooperative_id            INTEGER NOT NULL REFERENCES cooperatives (cooperative_id),
    full_name                 TEXT NOT NULL,
    national_id               TEXT NOT NULL UNIQUE,           -- synthetic cedula, PII
    phone                     TEXT NOT NULL,                  -- synthetic, PII
    account_number            TEXT NOT NULL UNIQUE,           -- synthetic, PII
    monthly_installment_cents INTEGER NOT NULL CHECK (monthly_installment_cents > 0),
    status                    TEXT NOT NULL CHECK (status IN ('active', 'delinquent', 'closed')),
    joined_on                 TEXT NOT NULL
);

CREATE TABLE debits (
    debit_id           INTEGER PRIMARY KEY,
    member_id          TEXT NOT NULL REFERENCES members (member_id),
    installment_number INTEGER NOT NULL,
    scheduled_on       TEXT NOT NULL,
    amount_cents       INTEGER NOT NULL CHECK (amount_cents > 0),
    status             TEXT NOT NULL CHECK (status IN ('succeeded', 'failed')),
    failure_reason     TEXT CHECK (
        failure_reason IN ('insufficient_funds', 'account_closed', 'invalid_account_data')
    ),
    -- a failed debit must have a reason; a successful one must not
    CHECK ((status = 'failed') = (failure_reason IS NOT NULL))
);
CREATE INDEX idx_debits_member_date ON debits (member_id, scheduled_on);

CREATE TABLE calls (
    call_id              INTEGER PRIMARY KEY,
    -- ID from the voice platform; UNIQUE makes webhook processing idempotent
    -- (the same event delivered twice inserts one row). NULL for seeded calls.
    external_call_id     TEXT UNIQUE,
    member_id            TEXT NOT NULL REFERENCES members (member_id),
    debit_id             INTEGER REFERENCES debits (debit_id),
    started_at           TEXT NOT NULL,
    duration_seconds     INTEGER NOT NULL CHECK (duration_seconds >= 0),
    outcome              TEXT NOT NULL CHECK (
        outcome IN ('promise_to_pay', 'refused', 'wrong_number',
                    'requested_human', 'dropped', 'no_answer')
    ),
    promised_amount_cents INTEGER CHECK (promised_amount_cents > 0),
    promised_on          TEXT,
    -- filled later by the post-call analysis pipeline
    summary              TEXT,
    needs_human_followup INTEGER CHECK (needs_human_followup IN (0, 1))
);
CREATE INDEX idx_calls_member_time ON calls (member_id, started_at);

CREATE TABLE payment_agreements (
    agreement_id       INTEGER PRIMARY KEY,
    member_id          TEXT NOT NULL REFERENCES members (member_id),
    created_at         TEXT NOT NULL,
    total_amount_cents INTEGER NOT NULL CHECK (total_amount_cents > 0),
    installments       INTEGER NOT NULL CHECK (installments BETWEEN 1 AND 12),
    first_due_on       TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('active', 'completed', 'broken')),
    approved_by        TEXT NOT NULL
);

-- Written only by the action agent, after explicit human approval.
CREATE TABLE debit_retries (
    retry_id      INTEGER PRIMARY KEY,
    debit_id      INTEGER NOT NULL REFERENCES debits (debit_id),
    scheduled_for TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('scheduled', 'executed', 'cancelled')),
    approved_by   TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

-- Every decision about an action: requested, blocked by policy, approved or rejected
-- by a person, executed or blocked at execution. Append-only: the triggers below
-- reject UPDATE and DELETE, so history cannot be rewritten even by buggy code.
CREATE TABLE action_audit (
    audit_id     INTEGER PRIMARY KEY,
    recorded_at  TEXT NOT NULL,  -- real UTC time, ISO 8601
    thread_id    TEXT NOT NULL,  -- conversation that requested the action
    tool_call_id TEXT NOT NULL,
    action       TEXT NOT NULL,
    member_id    TEXT,
    event        TEXT NOT NULL CHECK (
        event IN ('requested', 'blocked', 'approved', 'rejected', 'executed', 'execution_blocked')
    ),
    actor        TEXT NOT NULL,  -- 'assistant' or 'role:reviewer'
    detail       TEXT NOT NULL   -- JSON: plan, violations, reason, created row ID
);

CREATE TRIGGER action_audit_no_update BEFORE UPDATE ON action_audit
BEGIN
    SELECT RAISE(ABORT, 'action_audit is append-only');
END;

CREATE TRIGGER action_audit_no_delete BEFORE DELETE ON action_audit
BEGIN
    SELECT RAISE(ABORT, 'action_audit is append-only');
END;

-- Calls whose analysis could not be validated (after retries) or whose input was
-- unusable. A person reviews them; invalid data never reaches the calls table.
CREATE TABLE postcall_review_queue (
    review_id        INTEGER PRIMARY KEY,
    -- UNIQUE: a call is reviewed once. A webhook delivered again (while pending or
    -- after a dismissal) must not queue it a second time.
    external_call_id TEXT NOT NULL UNIQUE,
    member_id        TEXT,
    queued_at        TEXT NOT NULL,  -- real UTC time, ISO 8601
    reason           TEXT NOT NULL CHECK (reason IN ('invalid_input', 'validation_failed')),
    issues           TEXT NOT NULL,  -- JSON list of what failed
    analysis         TEXT,           -- JSON of the last extraction attempt, if any
    call             TEXT NOT NULL,  -- JSON of the call, transcript with personal data MASKED
    status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'resolved')),
    resolution       TEXT CHECK (resolution IN ('saved', 'dismissed')),
    resolved_by      TEXT,
    resolved_at      TEXT,
    CHECK ((status = 'resolved') = (resolution IS NOT NULL))
);
