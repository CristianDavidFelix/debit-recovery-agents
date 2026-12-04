"""Pure helpers for the policy agent: build the context, check citations, render.

Kept apart from the node so each step can be unit-tested without a model or an index.

Grounding has three lines of defence:
1. the retriever's relevance threshold (nothing relevant -> no LLM call at all);
2. the prompt (answer only from the excerpts, say "not answerable" otherwise);
3. ``grounded_citations``: a citation the model did not receive is discarded, and an
   answer left with no valid citation is replaced by the "not found" reply.
"""

from collections.abc import Iterable

from debit_recovery.rag import RetrievedChunk


def format_policy_context(chunks: Iterable[RetrievedChunk]) -> str:
    """Excerpts wrapped in tags that carry their citation label.

    The tags make each excerpt's boundaries and label unambiguous for the model.
    ``DemoChatModel``'s policy rule parses this exact format (a graph test covers it).
    """
    blocks = []
    for chunk in chunks:
        label = chunk.citation.replace('"', "'")
        blocks.append(f'<document citation="{label}">\n{chunk.text}\n</document>')
    return "\n\n".join(blocks)


def _clean_label(label: str) -> str:
    # Models sometimes wrap labels in brackets or quotes; the content must still match.
    return label.strip().strip("[]\"'").strip()


def grounded_citations(cited: Iterable[str], chunks: Iterable[RetrievedChunk]) -> list[str]:
    """Citations that match a retrieved excerpt, deduplicated, in the model's order."""
    allowed = {chunk.citation for chunk in chunks}
    valid = (label for label in map(_clean_label, cited) if label in allowed)
    return list(dict.fromkeys(valid))


def render_answer(answer: str, citations: list[str]) -> str:
    sources = "\n".join(f"- {citation}" for citation in citations)
    return f"{answer.strip()}\n\nFuentes:\n{sources}"
