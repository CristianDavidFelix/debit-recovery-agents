"""Mask personal data (PII) in free text before it reaches logs or traces.

Handled formats (Ecuador):
- email addresses                          -> [EMAIL]
- bank account numbers (11-20 digits)      -> [ACCOUNT ***1234]
- mobile phones: 09XXXXXXXX, +593 9X...    -> [PHONE ***4567]
- national ID (cedula): 10 digits,
  optionally written 123456789-0           -> [ID ***7890]

Known limitation: cedulas from Guayas start with "09", exactly like mobile phones,
so such a cedula is labelled PHONE. It is still masked; only the label can be wrong.
Masking is regex-based on purpose: it is fast, deterministic and explainable.
An NER model would catch more (e.g. names) at the cost of latency and false positives.
"""

import re
from collections.abc import Callable
from typing import NamedTuple


class _Rule(NamedTuple):
    label: str
    pattern: re.Pattern[str]
    keep_last: int  # digits left visible so an operator can still tell records apart


# Order matters: longer / more specific patterns run first, so a 12-digit account
# is not partially matched as a 10-digit ID.
_RULES: tuple[_Rule, ...] = (
    _Rule("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), 0),
    _Rule("ACCOUNT", re.compile(r"(?<!\d)\d{11,20}(?!\d)"), 4),
    _Rule(
        "PHONE",
        re.compile(
            r"(?:\+593[\s-]?9\d|(?<!\d)09\d)"  # +593 9X or 09X
            r"[\s-]?\d{3}[\s-]?\d{4}(?!\d)"
        ),
        4,
    ),
    _Rule("ID", re.compile(r"(?<!\d)\d{9}-?\d(?!\d)"), 4),
)


def _replacement(rule: _Rule) -> Callable[[re.Match[str]], str]:
    def replace(match: re.Match[str]) -> str:
        if rule.keep_last == 0:
            return f"[{rule.label}]"
        digits = re.sub(r"\D", "", match.group())
        return f"[{rule.label} ***{digits[-rule.keep_last :]}]"

    return replace


def mask_pii(text: str) -> str:
    """Return ``text`` with emails, accounts, phones and national IDs masked."""
    for rule in _RULES:
        text = rule.pattern.sub(_replacement(rule), text)
    return text


def contains_pii(text: str) -> bool:
    """True if any rule matches (useful for tests and for asserting clean logs)."""
    return any(rule.pattern.search(text) for rule in _RULES)
