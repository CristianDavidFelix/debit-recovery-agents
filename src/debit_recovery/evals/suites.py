"""The four evaluation suites. Each runs the project's real code on labelled cases
and returns (metrics, per-case rows). A failing case (provider error, timeout) is
recorded with its error and counted as wrong; the suite goes on."""

from collections.abc import Callable
from itertools import pairwise
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from debit_recovery.context import AppContext
from debit_recovery.evals.datasets import AssistantCase, PolicyCase, RouterCase
from debit_recovery.graphs.assistant.nodes import AssistantNodes, PolicySearch
from debit_recovery.graphs.assistant.state import AssistantState
from debit_recovery.postcall.graph import PostCallState
from debit_recovery.postcall.models import CallRecord, ExpectedAnalysis

Rows = list[dict[str, Any]]
SuiteOutput = tuple[dict[str, Any], Rows]


def ratio(correct: int, total: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "total": total,
        "rate": round(correct / total, 3) if total else None,
    }


def _attempt[T](fn: Callable[[], T]) -> tuple[T | None, str | None]:
    try:
        return fn(), None
    except Exception as error:  # recorded per case; the suite continues
        return None, f"{type(error).__name__}: {error}"


# ----------------------------------------------------------------------------- router
def run_router(nodes: AssistantNodes, cases: list[RouterCase]) -> SuiteOutput:
    rows: Rows = []
    for case in cases:
        state: AssistantState = {"messages": [HumanMessage(case.question)]}
        update, error = _attempt(lambda state=state: nodes.router(state))  # type: ignore[misc]
        got = update["intent"] if update else None
        rows.append(
            {"question": case.question, "expected": case.expected_intent, "got": got,
             "ok": got == case.expected_intent, "error": error}
        )  # fmt: skip
    metrics: dict[str, Any] = {"intent_accuracy": ratio(sum(r["ok"] for r in rows), len(rows))}
    for intent in sorted({c.expected_intent for c in cases}):
        mine = [r for r in rows if r["expected"] == intent]
        metrics[f"accuracy[{intent}]"] = ratio(sum(r["ok"] for r in mine), len(mine))
    return metrics, rows


# ----------------------------------------------------------------------------- policy RAG
def sweep_threshold(
    answerable_scores: list[float | None], unanswerable_top: list[float]
) -> dict[str, Any]:
    """Best relevance threshold for the retrieval gate alone (before the LLM).

    A threshold is right for an answerable case if the expected section scores at or
    above it, and for an unanswerable case if even the best chunk scores below it.
    Indicative only: it is fitted on the same few cases it is measured on.
    """
    observed = sorted({s for s in answerable_scores if s is not None} | set(unanswerable_top))
    if not observed:
        return {"threshold": None, "gate_accuracy": ratio(0, len(answerable_scores))}
    # Midpoints between neighbouring scores: a threshold in the middle of a gap keeps
    # a margin on both sides, instead of sitting exactly on one case's score.
    middles = [(low + high) / 2 for low, high in pairwise(observed)]
    candidates = [observed[0] - 0.01, *middles, observed[-1] + 0.01]

    def correct(t: float) -> int:
        ok_answerable = sum(1 for s in answerable_scores if s is not None and s >= t)
        return ok_answerable + sum(1 for s in unanswerable_top if s < t)

    best = max(correct(t) for t in candidates)
    tied = [t for t in candidates if correct(t) == best]
    threshold = tied[len(tied) // 2]
    total = len(answerable_scores) + len(unanswerable_top)
    return {"threshold": round(threshold, 4), "gate_accuracy": ratio(best, total)}


def run_policy(
    nodes: AssistantNodes, raw_search: PolicySearch, min_relevance: float, cases: list[PolicyCase]
) -> SuiteOutput:
    """``raw_search`` has no threshold: it shows where each answer ranked and scored."""
    rows: Rows = []
    for case in cases:
        raw, raw_error = _attempt(lambda q=case.question: raw_search.search(q))  # type: ignore[misc]
        ranked = [chunk.citation for chunk in raw or []]
        rank = (
            ranked.index(case.expected_citation) + 1 if case.expected_citation in ranked else None
        )
        state: AssistantState = {"messages": [HumanMessage(case.question)]}
        out, error = _attempt(lambda state=state: nodes.policy_agent(state))  # type: ignore[misc]
        cited = list(out["citations"]) if out else []
        expected = case.expected_citation
        rows.append({
            "question": case.question,
            "expected": expected,
            "got": cited,
            "ok": (expected in cited) if expected else (out is not None and not cited),
            "expected_rank": rank,
            "expected_score": raw[rank - 1].score if raw and rank else None,
            "top_score": raw[0].score if raw else 0.0,
            "error": error or raw_error,
        })  # fmt: skip

    answerable = [r for r in rows if r["expected"]]
    unanswerable = [r for r in rows if not r["expected"]]
    passes = [
        s is not None and s >= min_relevance for s in (r["expected_score"] for r in answerable)
    ]
    blocked = [r["top_score"] < min_relevance for r in unanswerable]
    current_gate = sum(passes) + sum(blocked)
    n_answerable, n_uncovered = len(answerable), len(unanswerable)
    metrics = {
        "answered_with_right_source": ratio(sum(r["ok"] for r in answerable), n_answerable),
        "said_not_found_when_uncovered": ratio(sum(r["ok"] for r in unanswerable), n_uncovered),
        "answered_uncovered_question": sum(1 for r in unanswerable if r["got"]),
        "retrieval_hit_at_k": ratio(sum(1 for r in answerable if r["expected_rank"]), n_answerable),
        "threshold": {
            "current": min_relevance,
            "current_gate_accuracy": ratio(current_gate, len(rows)),
            "suggested": sweep_threshold(
                [r["expected_score"] for r in answerable], [r["top_score"] for r in unanswerable]
            ),
        },
    }
    return metrics, rows


# ----------------------------------------------------------------------------- full graph
def _matches(got: Any, expected: Any) -> bool:
    if isinstance(expected, int):
        try:
            return int(got) == expected
        except (TypeError, ValueError):
            return False
    return str(got).strip().upper() == str(expected).strip().upper()


def _run_turn(
    graph: CompiledStateGraph[AssistantState, AppContext, AssistantState, AssistantState],
    context: AppContext,
    question: str,
    thread_id: str,
    seen: dict[str, Any],
) -> str:
    """Run one turn; record the router's intent and the first tool call in ``seen``.
    Returns how the turn ended."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    stream = graph.stream(
        {"messages": [HumanMessage(question)]}, config, context=context, stream_mode="updates"
    )
    for step in stream:
        for node, update in step.items():
            if not isinstance(update, dict):
                continue  # "__interrupt__" carries a tuple
            if node == "router":
                seen["intent"] = update.get("intent")
            if node in ("data_agent", "action_agent") and seen["call"] is None:
                calls = [m.tool_calls[0] for m in update.get("messages", [])
                         if isinstance(m, AIMessage) and m.tool_calls]  # fmt: skip
                seen["call"] = calls[0] if calls else None
    state = graph.get_state(config)
    if state.interrupts:
        return "waiting_for_review"
    last = state.values["messages"][-1]
    return "answered" if isinstance(last, AIMessage) and not last.tool_calls else "other"


def run_assistant(
    graph: CompiledStateGraph[AssistantState, AppContext, AssistantState, AssistantState],
    context: AppContext,
    cases: list[AssistantCase],
) -> SuiteOutput:
    """Each case is a new conversation in the full graph (in-memory checkpointer).
    Actions stop at the human review: nothing is executed."""
    rows: Rows = []
    for index, case in enumerate(cases):
        seen: dict[str, Any] = {"intent": None, "call": None}
        outcome, error = _attempt(
            lambda case=case, index=index, seen=seen: _run_turn(  # type: ignore[misc]
                graph, context, case.question, f"eval-{index}", seen
            )
        )
        call = seen["call"] or {}
        tool_ok = call.get("name") == case.expected_tool
        args_ok = tool_ok and all(
            _matches(call.get("args", {}).get(key), value)
            for key, value in case.expected_args.items()
        )
        rows.append({
            "question": case.question,
            "expected": {"intent": case.expected_intent, "tool": case.expected_tool,
                         "args": case.expected_args},
            "got": {"intent": seen["intent"], "tool": call.get("name"), "args": call.get("args"),
                    "outcome": outcome},
            "intent_ok": seen["intent"] == case.expected_intent,
            "ok": args_ok and outcome in ("answered", "waiting_for_review"),
            "error": error,
        })  # fmt: skip
    total = len(rows)
    metrics = {
        "intent_accuracy": ratio(sum(r["intent_ok"] for r in rows), total),
        "right_tool_and_args_and_completed": ratio(sum(r["ok"] for r in rows), total),
    }
    return metrics, rows


# ----------------------------------------------------------------------------- post-call
def run_postcall(
    graph: CompiledStateGraph[PostCallState, AppContext, PostCallState, PostCallState],
    context: AppContext,
    calls: list[CallRecord],
    expected: dict[str, ExpectedAnalysis],
) -> SuiteOutput:
    """Fields are compared on the LAST extraction attempt, even when the call ended in
    the review queue: the suite measures the model, the queue protects the data."""
    rows: Rows = []
    for call in calls:
        truth = expected[call.external_call_id]
        state, error = _attempt(lambda call=call: graph.invoke({"call": call}, context=context))  # type: ignore[misc]
        analysis = (state or {}).get("analysis")
        got = analysis.model_dump(mode="json", exclude={"summary"}) if analysis else None
        checks = {
            "outcome": analysis is not None and analysis.outcome == truth.outcome,
            "escalation": analysis is not None
            and analysis.escalation_reason == truth.escalation_reason,
            "followup": analysis is not None
            and analysis.needs_human_followup == truth.needs_human_followup,
            "amount": analysis is not None
            and analysis.promised_amount_usd == truth.promised_amount_usd,
            "date": analysis is not None and analysis.promised_on == truth.promised_on,
        }
        rows.append({
            "call": call.external_call_id,
            "expected": truth.model_dump(mode="json", exclude={"external_call_id"}),
            "got": got,
            "status": (state or {}).get("status"),
            "attempts": (state or {}).get("attempts", 0),
            "checks": checks,
            "ok": all(checks.values()),
            "error": error,
        })  # fmt: skip
    total = len(rows)
    promises = [r for r in rows if r["expected"]["outcome"] == "promise_to_pay"]

    def share(key: str, subset: Rows) -> dict[str, Any]:
        return ratio(sum(r["checks"][key] for r in subset), len(subset))

    metrics = {
        "all_fields_right": ratio(sum(r["ok"] for r in rows), total),
        "outcome_accuracy": share("outcome", rows),
        "escalation_accuracy": share("escalation", rows),
        "followup_accuracy": share("followup", rows),
        "promised_amount_accuracy": share("amount", promises),
        "promised_date_accuracy": share("date", promises),
        "valid_on_first_attempt": ratio(
            sum(1 for r in rows if r["status"] == "saved" and r["attempts"] == 1), total
        ),
        "saved": sum(1 for r in rows if r["status"] == "saved"),
        "queued_for_review": sum(1 for r in rows if r["status"] == "queued_for_review"),
        "errors": sum(1 for r in rows if r["error"]),
    }
    return metrics, rows
