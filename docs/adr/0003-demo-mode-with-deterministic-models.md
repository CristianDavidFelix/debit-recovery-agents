# ADR 0003: Demo mode with a deterministic, rule-based chat model

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

The repository must run right after `git clone`, without an API key, and the test
suite must be fast, free and deterministic. The graph relies on two model features:
`with_structured_output` (router, later extraction) and `bind_tools` (agents).

LangChain ships fake chat models (`FakeListChatModel`, `GenericFakeChatModel`), but
they replay a fixed list of responses in order. They cannot decide which tool to call
or which intent a question has, so the graph would not route or behave sensibly.

## Decision

Implement `DemoChatModel`, a `BaseChatModel` subclass driven by keyword rules
(`llm/demo_rules.py`):

- `with_structured_output(schema)` returns a runnable that fills the schema using a
  rule registered for that schema name (e.g. `RouteDecision` -> keyword intent classifier);
- `bind_tools(tools)` returns a copy that emits a tool call chosen by keywords, and turns
  tool results into a templated Spanish answer.

`DEMO_MODE=true` (the default) makes `get_chat_model()` return it. The graph code does
not know whether it talks to the demo model, Gemini or OpenAI.

## Consequences

**Benefits**

- Clone-and-run in minutes, at zero cost; the full graph (routing, tool calls, loop
  guard, and later human approval) is visible without credentials.
- Tests are deterministic and run offline in CI.
- It proves the dependency-injection boundary: swapping the model is a configuration change.

**Costs and limits**

- The rules only understand the phrasings used in the README, tests and eval dataset.
  It is not an AI and must not be presented as one.
- Demo-mode numbers are meaningless as quality metrics. Evaluation results in the README
  come only from runs against a real model.
- Tests in demo mode check the graph's wiring and guardrails, not the real model's
  judgement; the eval suite covers that.
