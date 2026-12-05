"""Run the post-call graph for one call or a batch: the entry point for the CLI and,
later, the webhook endpoint.

Batch rule: one failing call (provider timeout, rate limit, a bug) must not stop the
others. Its error is logged and reported, the batch continues, and because saving is
idempotent the whole file can simply be processed again: calls already saved or
queued are skipped as duplicates without spending tokens.
"""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph.state import CompiledStateGraph

from debit_recovery.context import AppContext
from debit_recovery.postcall.graph import PostCallState
from debit_recovery.postcall.models import CallRecord

logger = logging.getLogger(__name__)

ResultStatus = Literal["saved", "duplicate", "queued_for_review", "error"]
PostCallGraph = CompiledStateGraph[PostCallState, AppContext, PostCallState, PostCallState]


@dataclass(frozen=True)
class ProcessResult:
    external_call_id: str
    status: ResultStatus
    attempts: int = 0
    call_id: int | None = None
    review_id: int | None = None
    issues: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class BatchSummary:
    results: list[ProcessResult]

    @property
    def counts(self) -> Counter[str]:
        return Counter(result.status for result in self.results)

    @property
    def llm_calls(self) -> int:
        return sum(result.attempts for result in self.results)


class PostCallProcessor:
    def __init__(self, graph: PostCallGraph, context: AppContext) -> None:
        self._graph = graph
        self._context = context

    def process(self, call: CallRecord) -> ProcessResult:
        """Process one call. Infrastructure errors (provider, database) propagate."""
        state = self._graph.invoke({"call": call}, context=self._context)
        return ProcessResult(
            external_call_id=call.external_call_id,
            status=state["status"],
            attempts=state.get("attempts", 0),
            call_id=state.get("call_id"),
            review_id=state.get("review_id"),
            issues=list(state.get("issues", [])),
        )

    def process_batch(
        self,
        calls: Iterable[CallRecord],
        on_result: Callable[[ProcessResult], None] | None = None,
    ) -> BatchSummary:
        results = []
        for call in calls:
            try:
                result = self.process(call)
            except Exception as error:  # one bad call must not stop the batch
                logger.exception("Failed to process call %s", call.external_call_id)
                result = ProcessResult(
                    call.external_call_id, "error", error=f"{type(error).__name__}: {error}"
                )
            results.append(result)
            if on_result is not None:
                on_result(result)
        return BatchSummary(results)
