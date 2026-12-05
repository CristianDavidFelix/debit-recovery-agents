"""Human review of actions the assistant proposed (see ADR 0006).

The decision is validated as ``ReviewDecision`` before it reaches the graph. Note:
the reviewer's identity is taken from the body; until the API has authentication
(next session) anyone who can reach it can approve. Do not expose it publicly.
"""

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, status

from debit_recovery.api.dependencies import ServiceDep
from debit_recovery.api.schemas import THREAD_ID_PATTERN, PendingReviewResponse, TurnResponse
from debit_recovery.graphs.assistant.state import ReviewDecision
from debit_recovery.service import NoPendingApprovalError

router = APIRouter(tags=["approvals"])
ThreadPath = Annotated[str, Path(pattern=THREAD_ID_PATTERN)]


@router.get("/approvals")
def list_pending(service: ServiceDep) -> list[PendingReviewResponse]:
    """Every action waiting for a reviewer, oldest first."""
    return [PendingReviewResponse.from_pending(p) for p in service.pending_reviews()]


@router.get("/threads/{thread_id}/approval", responses={404: {"description": "Nothing pending."}})
def get_pending(thread_id: ThreadPath, service: ServiceDep) -> dict[str, Any]:
    request = service.pending_approval(thread_id)
    if request is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No action waiting for review.")
    return request


@router.post(
    "/threads/{thread_id}/approval",
    responses={409: {"description": "The thread has no action waiting for review."}},
)
def decide(thread_id: ThreadPath, decision: ReviewDecision, service: ServiceDep) -> TurnResponse:
    """Approve or reject the pending action; the turn then continues to its answer."""
    try:
        result = service.review(thread_id, decision)
    except NoPendingApprovalError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    return TurnResponse.from_result(result)
