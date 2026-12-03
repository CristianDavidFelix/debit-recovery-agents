"""Tests for PII masking. All values are synthetic."""

import pytest

from debit_recovery.guardrails.pii import contains_pii, mask_pii


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # national ID (cedula)
        ("cedula 9912345678", "cedula [ID ***5678]"),
        ("cedula 991234567-8", "cedula [ID ***5678]"),
        # phones
        ("llamar al 0900123456", "llamar al [PHONE ***3456]"),
        ("llamar al 090 012 3456", "llamar al [PHONE ***3456]"),
        ("llamar al +593 90 012 3456", "llamar al [PHONE ***3456]"),
        # account numbers
        ("cuenta 000112345678", "cuenta [ACCOUNT ***5678]"),
        # email
        ("escribir a ana.perez@example.com", "escribir a [EMAIL]"),
    ],
)
def test_masks_each_pii_type(text: str, expected: str) -> None:
    assert mask_pii(text) == expected


def test_masks_several_values_in_one_text() -> None:
    text = "Socio 9912345678, tel 0900123456, cuenta 000112345678."

    masked = mask_pii(text)

    assert masked == "Socio [ID ***5678], tel [PHONE ***3456], cuenta [ACCOUNT ***5678]."
    assert not contains_pii(masked)


@pytest.mark.parametrize(
    "text",
    [
        "member M0042 owes 120.00 USD",  # member IDs are internal, not PII
        "debit on 2026-11-05, installment 3",  # dates
        "amount 123456",  # short numbers
        "",
    ],
)
def test_leaves_non_pii_untouched(text: str) -> None:
    assert mask_pii(text) == text
    assert not contains_pii(text)


def test_does_not_mask_part_of_a_longer_number() -> None:
    # a 12-digit account must not be split into a 10-digit "ID" plus leftovers
    assert mask_pii("000112345678") == "[ACCOUNT ***5678]"


def test_masking_is_idempotent() -> None:
    once = mask_pii("cedula 9912345678 tel 0900123456")

    assert mask_pii(once) == once
