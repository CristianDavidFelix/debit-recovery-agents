# ADR 0002: A structured-output router instead of a supervisor agent

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

The assistant has specialized agents: data (SQL tools), policy (RAG) and actions
(human-approved writes). Something must decide which one handles each user turn.
Common multi-agent patterns:

1. **Router:** one LLM call classifies the message into an intent; a conditional edge
   sends the turn to exactly one agent.
2. **Supervisor:** an LLM in a loop delegates to agents, reads their results, and
   decides again, possibly calling several agents per turn before answering.
3. **Single agent with all tools:** one LLM sees every tool and decides alone.

## Decision

Use a router: `llm.with_structured_output(RouteDecision)` returns a Pydantic object
with `reasoning` and `intent` (one of `consulta_estado`, `consulta_politica`,
`solicitar_accion`, `fuera_de_alcance`), and `add_conditional_edges` maps the intent
to a node. Out-of-scope requests get a fixed reply without any further LLM call.

## Consequences

**Benefits**

- **Cost and latency:** one small classification call per turn, instead of a supervisor
  that calls the LLM before and after every delegation.
- **Evaluability:** the intent is a single label, so router accuracy is a simple metric
  over a labelled dataset (see `evals/`).
- **Least privilege:** each agent only gets its own tools. The data agent cannot reach
  the action tools; a prompt injection in a data question cannot trigger a write.
- **Predictable control flow:** the graph structure, not the LLM, decides what can
  happen after each step, which makes the graph easy to draw, test and explain.

**Costs**

- A turn that mixes intents ("what does M0042 owe, and can we retry the debit?") is
  handled by one agent only. The user has to ask the second part separately.
- Misclassification sends the user to the wrong agent; the eval suite tracks this.

## When a supervisor would be the better choice

When tasks need several agents to collaborate on one request (research, then
calculation, then drafting), or when the sequence of steps cannot be known in advance.
The current graph can evolve into that: replace the router node with a supervisor
node that loops, keeping the same specialized agents as nodes.
