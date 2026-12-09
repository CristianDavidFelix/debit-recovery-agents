# Evaluation run 2026-12-09T15:57:30+00:00

- Model: `gemini-3.5-flash-lite` (google_genai)
- Embeddings: `google_genai-gemini-embedding-001`
- Prompts: `2026-12-05.1` · commit `0fcfe04` · data as of 2026-11-30
- Requests: 14 · tokens in/out: 6,645 / 1,098

## policy

| Metric | Result |
|---|---|
| answered_with_right_source | 14/14 (100%) |
| said_not_found_when_uncovered | 6/6 (100%) |
| answered_uncovered_question | 0 |
| retrieval_hit_at_k | 14/14 (100%) |
| threshold (current) | 0.7 → gate 20/20 (100%) |
| threshold (suggested, indicative) | 0.7157 → gate 20/20 (100%) |
| cases lost to errors (counted as wrong) | 0 |
| requests · tokens in/out · time | 14 · 6,645 / 1,098 · 85 s |
