# ADR 0008: API key for clients, signed webhook, synchronous call processing

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

The API exposes actions with consequences: approving a debit retry, saving a
reviewed call. It also accepts finished calls from a voice platform, usually through
n8n. A demo must still run on a fresh clone without any configuration. Three
questions:

1. How do clients (the UI, n8n) authenticate?
2. How do we know a "call completed" request really comes from our integration?
3. Should a call be processed inside the request or in a background job?

## Decision

**1. One API key for client applications** (`API_AUTH_KEY`, `X-API-Key` header),
compared in constant time and required on every route except `/health` and the
webhook. If the key is unset, the API is open and a warning is logged at startup.
That keeps the 5-minute demo working on localhost.
The key authenticates the *application*, not the person: the reviewer's name still
comes from the request body. Real per-user identity (OIDC/SSO, with the reviewer
taken from the token) is the production step. We did not build it, because it adds
an identity provider to a demo without teaching anything new about agents.

**2. HMAC-SHA256 signature on the webhook** (`WEBHOOK_SECRET`), the scheme most
webhook providers use:
- The signature covers `"{timestamp}.{raw body}"`. Any change to the bytes breaks it,
  and the timestamp cannot be swapped.
- Requests outside a 5-minute window are refused (replay protection).
- The signature is verified before the body is parsed: unsigned input is never
  deserialized.
- With no secret configured, the webhook is **disabled** (503), never open. An open
  webhook would let anyone write calls into the database.

The API key is not reused for the webhook. A signature also proves the body was not
modified, and the sender (n8n) only needs a signing secret, not access to the whole
API.

**3. Synchronous processing.** The webhook runs `PostCallProcessor.process` in a
worker thread and answers with the outcome (saved, duplicate or queued_for_review).
If processing fails it answers 503 with `Retry-After`, and the sender retries. That
is safe because processing is idempotent (ADR 0007).

**Vendor-neutral contract.** The API accepts only `CallRecord`. Adapting each voice
platform's payload happens in n8n (`docs/integrations/n8n-call-completed.json`), so
changing providers does not touch the API.

## Consequences

- A fresh clone works with no keys. Setting two variables secures it, and
  `/health` stays public for Docker and load-balancer probes.
- Synchronous processing keeps the sender's retry as the only recovery mechanism,
  with no queue to operate. The cost: the request lasts as long as the LLM call
  (seconds, or longer when validation forces a retry). A platform that needs a reply
  in under a few seconds, or high call volume, requires durable intake: store the raw
  event, reply 202, and process from a queue with its own retries. `PostCallProcessor`
  would not change.
- One shared API key cannot tell clients apart or be revoked for just one of them.
  Acceptable for a single UI and a single n8n; not for third parties.
- The n8n workflow was verified end to end with n8n 3.5.4 in Docker: a sample event
  went in, a signed call came out, and it was saved. A re-delivery was a duplicate
  (details in `docs/voice-integration.md`).
