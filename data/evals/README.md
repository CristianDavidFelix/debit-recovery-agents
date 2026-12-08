# Evaluation datasets

Hand-written cases with their expected result. The questions are synthetic; members
(`M0001`–`M0060`) exist in the seeded database (seed 42).

| File | Cases | Each case says |
|------|-------|----------------|
| `router.jsonl` | 24 (6 per intent) | the intent the router must choose |
| `policy.jsonl` | 20 (14 answerable, 6 not covered by any policy) | the section that answers it (`file > section`), or `null` if the assistant must say it does not know |
| `assistant.jsonl` | 8 (5 data, 3 actions) | intent, first tool call and the arguments that must match |

The post-call suite uses `data/transcripts/calls.jsonl` with its ground truth
`expected.jsonl` (24 calls).

The expected citations were written by reading each policy section. They are the
section that contains the answer, not the only text that mentions the topic.
