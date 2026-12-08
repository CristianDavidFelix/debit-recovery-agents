"""HMAC-SHA256 signatures for webhook requests.

The sender signs ``"{timestamp}.{raw body}"`` with the shared secret and sends:

    X-Webhook-Timestamp: 1764950400
    X-Webhook-Signature: sha256=<hex digest>

Signing the RAW bytes (not re-serialized JSON) means any change to the body breaks
the signature. The timestamp is inside the signature, so an old request cannot be
replayed with a new timestamp; requests older than the tolerance are refused.
"""

import hashlib
import hmac
import time

SIGNATURE_HEADER = "X-Webhook-Signature"
TIMESTAMP_HEADER = "X-Webhook-Timestamp"
_PREFIX = "sha256="


class InvalidSignatureError(Exception):
    pass


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """The value of the signature header for this timestamp and body."""
    message = timestamp.encode() + b"." + body
    return _PREFIX + hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def signed_headers(secret: str, body: bytes, *, now: float | None = None) -> dict[str, str]:
    """Headers a sender adds to a request (used by the demo sender and tests)."""
    timestamp = str(int(time.time() if now is None else now))
    return {TIMESTAMP_HEADER: timestamp, SIGNATURE_HEADER: sign(secret, timestamp, body)}


def verify(
    secret: str,
    body: bytes,
    timestamp: str | None,
    signature: str | None,
    *,
    tolerance_seconds: int,
    now: float | None = None,
) -> None:
    """Raise ``InvalidSignatureError`` unless the request is signed and recent."""
    if not timestamp or not signature:
        raise InvalidSignatureError("missing signature headers")
    try:
        sent_at = int(timestamp)
    except ValueError as error:
        raise InvalidSignatureError("invalid timestamp") from error
    current = time.time() if now is None else now
    if abs(current - sent_at) > tolerance_seconds:
        raise InvalidSignatureError("timestamp outside the allowed window")
    # compare_digest takes the same time whether the first or the last byte differs,
    # so an attacker cannot guess the signature byte by byte from response times.
    if not hmac.compare_digest(sign(secret, timestamp, body), signature):
        raise InvalidSignatureError("signature does not match")
