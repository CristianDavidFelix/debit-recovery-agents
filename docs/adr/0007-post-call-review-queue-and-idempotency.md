# ADR 0007: Post-call pipeline with a review queue and idempotent processing

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

When a collection call ends, the voice platform sends its transcript. An LLM extracts
the outcome, the promised amount and date, and any escalation trigger. That result
feeds the collections workflow, so it must be right or not be stored at all. Calls
arrive in batches or by webhook, nobody is watching while they are processed, and
webhooks are delivered *at least once*: the same call can arrive twice.

The assistant already has a human step, `interrupt()` (ADR 0006). The question was
whether the post-call pipeline should use it as well.

## Decision

- **A workflow graph, not an agent.** `prepare → extract → validate → save`. If
  validation fails, `extract` runs again with the issues as feedback, at most
  `MAX_EXTRACTION_ATTEMPTS` times. After that the call goes to `queue_for_review`.
  There are no tools and no free choices for the model.
- **Validation in code.** The amount must be one the member said (grounding). The date
  must be within 60 days. Fields must be consistent with the outcome, and the summary
  must contain no personal data. The model's output is a proposal; `calls` only
  receives what passed these checks.
- **A review queue table instead of `interrupt()`.** Pausing the graph suits a
  conversation where someone is waiting. Here a batch of 500 calls would leave 500
  paused threads and need a checkpointer for each, and the reviewer works hours later
  from a list. A table (`postcall_review_queue`) is that list. The graph finishes for
  every call, so it needs no checkpointer.
- **Idempotency in the database.** `external_call_id` is `UNIQUE` in `calls` and in the
  queue. `prepare` skips a call that was already received (saved, pending or
  dismissed) before spending tokens. The inserts use `ON CONFLICT DO NOTHING`, so two
  workers that race on the same call still store it once.
- **The queue stores the call masked.** The reviewer needs the transcript, but the
  queue does not need phone, ID or account numbers. They are masked before storage,
  just as they are masked before the LLM sees them.
- **A human goes through the same checks.** `resolve_with_analysis` runs
  `validate_analysis` on the reviewer's input. It saves the call and closes the review
  in one transaction, through the same `insert_call` the graph uses.
- **Failures are isolated.** `PostCallProcessor.process_batch` records an exception as an
  `error` result and continues with the next call. Re-running the file is safe and
  cheap, because duplicates cost no LLM call.

## Consequences

- Invalid or unverifiable extractions never reach `calls`. The cost is review work,
  which shrinks as the prompt and the model improve. Evals will measure how much.
- A dismissed call stays "received": delivering it again changes nothing. To process
  it again (for example, after the member is registered), an operator must remove it
  from the queue. That is deliberate, because silently re-processing is the riskier
  default.
- The queue has no assignment or locking between reviewers. Resolving checks that the
  review is still pending inside the transaction, so a second reviewer gets an error,
  not a double save.
- The same `PostCallProcessor` will back the webhook endpoint (Phase 6). Only the
  transport changes.
