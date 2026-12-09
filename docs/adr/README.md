# Architecture Decision Records

Short records of the important technical decisions: the context, what was decided,
and the trade-offs accepted.

| ADR | Decision |
|-----|----------|
| [0001](0001-parameterized-tools-over-text-to-sql.md) | Parameterized query tools instead of text-to-SQL |
| [0002](0002-router-over-supervisor.md) | A structured-output router instead of a supervisor agent |
| [0003](0003-demo-mode-with-deterministic-models.md) | Demo mode with a deterministic, rule-based chat model |
| [0004](0004-chroma-as-local-vector-store.md) | Chroma as the local vector store, one collection per embedding model |
| [0005](0005-policy-rag-as-a-fixed-chain.md) | Policy answers as a fixed retrieve-then-answer chain with checked citations |
| [0006](0006-human-approval-with-interrupt.md) | Human approval of actions with `interrupt()`, re-validation and an audit log |
| [0007](0007-post-call-review-queue-and-idempotency.md) | Post-call pipeline with validation, a review queue and idempotent processing |
| [0008](0008-api-authentication-and-signed-webhook.md) | API key for clients, HMAC-signed webhook, synchronous call processing |
| [0009](0009-relevance-threshold-from-evals.md) | Relevance threshold for real embeddings, calibrated with the policy evals |
