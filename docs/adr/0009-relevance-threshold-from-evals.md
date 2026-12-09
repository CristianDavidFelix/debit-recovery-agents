# ADR 0009: Relevance threshold for real embeddings, calibrated with the policy evals

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

The policy agent drops retrieved chunks that score below a relevance threshold; when
none is left it answers "not found" without calling the model (ADR 0005). The first
value for real embeddings, 0.55, was a guess. Cosine relevance ranges depend on the
embedding model, so the threshold has to be measured, not chosen.

The policy eval suite runs 20 questions with `gemini-embedding-001`: 14 that a policy
section answers and 6 that no policy covers. Run of 2026-12-09
([report](../evals/2026-12-09-gemini-3.5-flash-lite.md)):

| | Lowest | Highest |
|---|---|---|
| Score of the right section, answerable questions (14) | 0.748 | 0.844 |
| Best score of any chunk, uncovered questions (6) | 0.590 | 0.684 |

The right section was the top result for all 14. At 0.55 the gate let all 6
uncovered questions through; the model then said "not found" for each, but that is
one model call per question and a single line of defence.

## Decision

Default threshold for real embeddings: **0.70** (`RAG_MIN_RELEVANCE` overrides it).

The sweep in the eval report now proposes the midpoint of the gap between the two
groups (0.716) instead of a value sitting on one case's score. 0.70 rounds it down,
towards recall: blocking a question the policies answer is worse than letting an
uncovered one reach the model, which has its own "not found" check.

## Consequences

- The two defences are independent: the gate blocks off-topic questions before any
  model call, and the grounded-answer check catches what gets through.
- The margin is small (0.016 above the highest uncovered question, 0.048 below the
  lowest answerable one) and measured on 20 hand-written questions. Questions phrased
  differently from the policy text may score lower; more cases would tighten it.
- Changing the embedding model invalidates the value: re-run the policy suite
  (`scripts/run_evals.py --suite policy`) and recalibrate.
