"""Chat with the assistant, streamed as Server-Sent Events.

Events, in order:
    thread              {"thread_id"}                      always first
    step                StepEvent                          one per graph step
    answer              TurnResponse                       the turn ended with an answer
    approval_required   TurnResponse                       paused: an action needs a reviewer
    error               {"message"}                        the turn failed mid-stream

Why the checks live in a dependency: once the first event is sent the status is
already 200, so an error raised inside the generator cannot become a 409/422. The
dependency runs before streaming starts (verified: an HTTPException raised inside the
generator yields an empty 200).

The endpoint is a sync generator: FastAPI iterates it in a worker thread, so the
synchronous graph never blocks the event loop.
"""

import logging
from collections.abc import Iterable, Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from debit_recovery.api.dependencies import ServiceDep
from debit_recovery.api.schemas import ChatRequest, ErrorEvent, StepEvent, TurnResponse
from debit_recovery.service import PendingApprovalError, TurnEvent, TurnResult

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class _Turn:
    def __init__(self, thread_id: str, events: Iterator[TurnEvent]) -> None:
        self.thread_id = thread_id
        self.events = events


def start_turn(body: ChatRequest, service: ServiceDep) -> _Turn:
    thread_id = body.thread_id or service.new_thread_id()
    try:
        return _Turn(thread_id, service.ask_stream(thread_id, body.message))
    except PendingApprovalError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"{error} Approve or reject it first: POST /threads/{thread_id}/approval",
        ) from error


@router.post(
    "/chat",
    response_class=EventSourceResponse,
    responses={409: {"description": "The thread has an action waiting for review."}},
)
def chat(turn: Annotated[_Turn, Depends(start_turn)]) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(event="thread", data={"thread_id": turn.thread_id})
    try:
        for event in turn.events:
            if isinstance(event, TurnResult):
                response = TurnResponse.from_result(event)
                name = "answer" if response.status == "answered" else "approval_required"
                yield ServerSentEvent(event=name, data=response.model_dump(mode="json"))
            else:
                step = StepEvent.from_update(event.node, event.update)
                yield ServerSentEvent(event="step", data=step.model_dump(mode="json"))
    except Exception:  # the status is already 200: report the failure as an event
        logger.exception("Chat turn failed on thread %s", turn.thread_id)
        error = ErrorEvent(message="The assistant failed to answer. Try again later.")
        yield ServerSentEvent(event="error", data=error.model_dump())
