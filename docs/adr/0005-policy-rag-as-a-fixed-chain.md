# ADR 0005: Policy answers as a fixed retrieve-then-answer chain with checked citations

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

Collections operators ask rule questions ("¿cuántos reintentos se permiten?"). A wrong
answer here is worse than no answer: an operator could break a contact-hours rule or
offer an agreement the policy does not allow. Answers must be traceable to a document
and section, and the assistant must say "I don't know" when the policies do not cover
the question.

Options considered:

1. **Agentic RAG**: give the model a `search_policies` tool and let it decide when and
   how often to search.
2. **Fixed chain**: always retrieve once with the user's question, then ask the model to
   answer from those excerpts only, with structured output.

## Decision

Use a fixed chain inside the `policy_agent` node:

1. **Retrieve** the top-k excerpts above the relevance threshold (ADR 0004). If none
   qualify, reply "not found" **without calling the model**.
2. **Answer** with `with_structured_output(PolicyAnswer)`: `answerable` (decided first),
   `answer`, and `citations`. The excerpts go in the system prompt, each wrapped in a
   `<document citation="file.md > Section">` tag.
3. **Check** the output in code: citations the model did not receive are discarded,
   and an answer that is not answerable, is empty, or has no valid citation becomes the
   fixed "not found" reply.
4. **Render** the sources deterministically (`Fuentes:` list) and store them in the
   `citations` state field for the UI and the evals.

The node depends on a small `PolicySearch` protocol, not on Chroma, so tests inject
fakes (an empty search, a model that cites invented sources).

## Consequences

- Every policy question costs exactly one search and at most one model call; a router
  already decided the question is about policy, so a tool-calling loop would only add a
  call and the option to skip retrieval.
- Three independent defences against hallucination: relevance threshold, prompt,
  and the citation check. The last one is deterministic and unit-tested.
- Citations are labels the code controls, so they are always well-formed and clickable
  in a UI. The model cannot invent a source, though it can still cite a real source
  for a wrong statement; groundedness is measured with an LLM-as-judge in the evals.
- **Limitation:** retrieval uses only the latest user message, so a follow-up like
  "¿y si la cuenta está cerrada?" retrieves with less context. The model still sees the
  recent conversation. Next step if the evals show it matters: rewrite follow-ups into
  standalone questions before retrieving.
- **Demo mode:** `DemoChatModel` quotes the excerpt that mentions most of the question's
  key terms and reports "not answerable" when none mentions enough of them. It is a
  word-overlap stand-in for reading comprehension, good enough to show the flow; answer
  quality is measured with a real model.
