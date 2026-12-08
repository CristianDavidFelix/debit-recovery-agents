"""Tests of the webhook signature scheme."""

import pytest

from debit_recovery.api.signing import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    InvalidSignatureError,
    sign,
    signed_headers,
    verify,
)

SECRET = "test-secret"  # pragma: allowlist secret
BODY = b'{"external_call_id": "call-0001"}'
NOW = 1_764_950_400.0


def check(body: bytes, headers: dict[str, str], *, secret: str = SECRET, now: float = NOW) -> None:
    verify(
        secret,
        body,
        headers.get(TIMESTAMP_HEADER),
        headers.get(SIGNATURE_HEADER),
        tolerance_seconds=300,
        now=now,
    )


def test_signed_request_is_accepted() -> None:
    headers = signed_headers(SECRET, BODY, now=NOW)

    check(BODY, headers)
    assert headers[SIGNATURE_HEADER].startswith("sha256=")


@pytest.mark.parametrize(
    ("body", "secret", "now", "message"),
    [
        (BODY + b" ", SECRET, NOW, "does not match"),  # body changed
        (BODY, "other-secret", NOW, "does not match"),  # wrong secret
        (BODY, SECRET, NOW + 301, "outside the allowed window"),  # replayed later
        (BODY, SECRET, NOW - 301, "outside the allowed window"),  # clock far ahead
    ],
)
def test_tampered_or_stale_request_is_refused(
    body: bytes, secret: str, now: float, message: str
) -> None:
    headers = signed_headers(SECRET, BODY, now=NOW)

    with pytest.raises(InvalidSignatureError, match=message):
        check(body, headers, secret=secret, now=now)


def test_timestamp_is_part_of_the_signature() -> None:
    headers = signed_headers(SECRET, BODY, now=NOW)
    headers[TIMESTAMP_HEADER] = str(int(NOW) + 10)  # fresh timestamp, old signature

    with pytest.raises(InvalidSignatureError, match="does not match"):
        check(BODY, headers)


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({}, "missing"),
        ({TIMESTAMP_HEADER: "1764950400"}, "missing"),
        ({TIMESTAMP_HEADER: "yesterday", SIGNATURE_HEADER: "sha256=00"}, "invalid timestamp"),
    ],
)
def test_malformed_headers_are_refused(headers: dict[str, str], message: str) -> None:
    with pytest.raises(InvalidSignatureError, match=message):
        check(BODY, headers)


def test_signature_matches_the_documented_formula() -> None:
    import hashlib
    import hmac

    expected = hmac.new(SECRET.encode(), b"1764950400." + BODY, hashlib.sha256).hexdigest()

    assert sign(SECRET, "1764950400", BODY) == f"sha256={expected}"
