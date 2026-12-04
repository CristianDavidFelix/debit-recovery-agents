"""Tests for the policy agent's pure helpers (context, citation check, rendering)."""

from debit_recovery.graphs.assistant.policy_rag import (
    format_policy_context,
    grounded_citations,
    render_answer,
)
from debit_recovery.rag import RetrievedChunk

RETRIES = RetrievedChunk(
    source="reintentos-debito.md",
    title="Política de reintentos",
    section="Número máximo",
    text="Política de reintentos > Número máximo\nComo máximo 2 reintentos.",
    score=0.8,
)
HOURS = RetrievedChunk(
    source="horarios-de-contacto.md",
    title="Horarios",
    section="Horarios permitidos",
    text="Horarios > Horarios permitidos\nDe lunes a viernes.",
    score=0.5,
)


def test_context_tags_each_excerpt_with_its_citation_in_order() -> None:
    context = format_policy_context([RETRIES, HOURS])

    assert context == (
        '<document citation="reintentos-debito.md > Número máximo">\n'
        "Política de reintentos > Número máximo\nComo máximo 2 reintentos.\n"
        "</document>\n\n"
        '<document citation="horarios-de-contacto.md > Horarios permitidos">\n'
        "Horarios > Horarios permitidos\nDe lunes a viernes.\n"
        "</document>"
    )


def test_grounded_citations_drop_sources_that_were_not_retrieved() -> None:
    cited = ["inventada.md > Algo", "horarios-de-contacto.md > Horarios permitidos"]

    assert grounded_citations(cited, [RETRIES, HOURS]) == [
        "horarios-de-contacto.md > Horarios permitidos"
    ]


def test_grounded_citations_tolerate_brackets_and_duplicates() -> None:
    cited = [
        "[reintentos-debito.md > Número máximo]",
        " reintentos-debito.md > Número máximo ",
        '"horarios-de-contacto.md > Horarios permitidos"',
    ]

    assert grounded_citations(cited, [RETRIES, HOURS]) == [
        "reintentos-debito.md > Número máximo",
        "horarios-de-contacto.md > Horarios permitidos",
    ]


def test_render_answer_lists_the_sources() -> None:
    rendered = render_answer("  Como máximo 2.  ", ["reintentos-debito.md > Número máximo"])

    assert rendered == "Como máximo 2.\n\nFuentes:\n- reintentos-debito.md > Número máximo"
