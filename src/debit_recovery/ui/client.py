"""Typed HTTP client of the API, used by the Streamlit UI.

It takes an ``httpx.Client``, so tests pass FastAPI's ``TestClient`` (an httpx client
bound to the app in memory) and exercise the real API without a network.
"""

from collections.abc import Iterator
from typing import Any

import httpx

from debit_recovery.config import Settings
from debit_recovery.ui.sse import SseEvent, parse_sse


class ApiError(Exception):
    """The API answered with an error status; ``detail`` is its explanation."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    raise ApiError(response.status_code, detail)


class ApiClient:
    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    @classmethod
    def from_settings(cls, settings: Settings) -> "ApiClient":
        headers = {}
        if settings.api_auth_key is not None:
            headers["X-API-Key"] = settings.api_auth_key.get_secret_value()
        # Long read timeout: a real LLM turn can take a while between events.
        timeout = httpx.Timeout(10.0, read=120.0)
        return cls(httpx.Client(base_url=settings.api_url, headers=headers, timeout=timeout))

    def health(self) -> dict[str, Any]:
        response = self._http.get("/health")
        _raise_for_status(response)
        result: dict[str, Any] = response.json()
        return result

    def chat(self, message: str, thread_id: str | None = None) -> Iterator[SseEvent]:
        """Stream a turn. Raises ``ApiError`` (e.g. 409, thread waiting for review)
        when iteration starts, before any event."""
        body: dict[str, Any] = {"message": message}
        if thread_id:
            body["thread_id"] = thread_id
        with self._http.stream("POST", "/chat", json=body) as response:
            if not response.is_success:
                response.read()
                _raise_for_status(response)
            yield from parse_sse(response.iter_lines())

    def pending_approvals(self) -> list[dict[str, Any]]:
        response = self._http.get("/approvals")
        _raise_for_status(response)
        result: list[dict[str, Any]] = response.json()
        return result

    def decide(
        self, thread_id: str, decision: str, reviewer: str, role: str, reason: str = ""
    ) -> dict[str, Any]:
        """Approve or reject the pending action; returns the turn's final response."""
        response = self._http.post(
            f"/threads/{thread_id}/approval",
            json={"decision": decision, "reviewer": reviewer, "role": role, "reason": reason},
        )
        _raise_for_status(response)
        result: dict[str, Any] = response.json()
        return result

    # ------------------------------------------------------------------ post-call reviews
    def pending_call_reviews(self) -> list[dict[str, Any]]:
        response = self._http.get("/postcall/reviews")
        _raise_for_status(response)
        result: list[dict[str, Any]] = response.json()
        return result

    def resolve_call_review(
        self, review_id: int, reviewer: str, analysis: dict[str, Any]
    ) -> dict[str, Any]:
        """Save a corrected analysis. A 422 ``ApiError`` lists the failed checks."""
        response = self._http.post(
            f"/postcall/reviews/{review_id}/resolve",
            json={"reviewer": reviewer, "analysis": analysis},
        )
        _raise_for_status(response)
        result: dict[str, Any] = response.json()
        return result

    def dismiss_call_review(self, review_id: int, reviewer: str) -> dict[str, Any]:
        response = self._http.post(
            f"/postcall/reviews/{review_id}/dismiss", json={"reviewer": reviewer}
        )
        _raise_for_status(response)
        result: dict[str, Any] = response.json()
        return result
