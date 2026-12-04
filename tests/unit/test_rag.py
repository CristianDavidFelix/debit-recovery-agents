"""Tests for demo embeddings, chunking, indexing and retrieval."""

import math
from pathlib import Path

import pytest

from debit_recovery.config import Settings
from debit_recovery.llm import DemoEmbeddings, embeddings_signature
from debit_recovery.rag import PolicyIndexMissingError, PolicyRetriever, build_policy_index
from debit_recovery.rag.ingest import (
    CHUNK_SIZE,
    chroma_client,
    collection_name,
    load_policy_documents,
    split_policies,
)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ----------------------------------------------------------------------------- embeddings
def test_demo_embeddings_are_deterministic_and_normalized() -> None:
    first = DemoEmbeddings().embed_query("¿Cuántos reintentos se permiten?")
    second = DemoEmbeddings().embed_query("¿Cuántos reintentos se permiten?")

    assert first == second
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


def test_demo_embeddings_ignore_accents_case_and_inflection() -> None:
    emb = DemoEmbeddings()

    assert emb.embed_query("REINTENTOS de Débito") == emb.embed_query("reintentar debitos")


def test_shared_words_score_higher_than_unrelated_text() -> None:
    emb = DemoEmbeddings()
    query = emb.embed_query("horario para llamar")

    related = _cosine(query, emb.embed_query("Horarios permitidos para llamadas"))
    unrelated = _cosine(query, emb.embed_query("receta de pizza napolitana"))

    assert related > 0.5
    assert unrelated == 0.0


def test_text_without_content_words_gives_zero_vector() -> None:
    assert set(DemoEmbeddings().embed_query("de la que")) == {0.0}


# ----------------------------------------------------------------------------- chunking
def test_every_policy_is_loaded(policies_dir: Path) -> None:
    sources = {d.metadata["source"] for d in load_policy_documents(policies_dir)}

    assert len(sources) == 6
    assert "reintentos-debito.md" in sources


def test_chunks_carry_citation_metadata_and_stable_ids(policies_dir: Path) -> None:
    chunks = split_policies(load_policy_documents(policies_dir))
    ids = [c.id for c in chunks]

    assert len(ids) == len(set(ids))  # unique
    assert ids == [c.id for c in split_policies(load_policy_documents(policies_dir))]  # stable
    for chunk in chunks:
        assert chunk.metadata.keys() == {"source", "title", "section"}
        # the heading travels with the text (contextual chunk header)
        assert chunk.page_content.startswith(f"{chunk.metadata['title']} > ")


def test_sections_become_separate_chunks(policies_dir: Path) -> None:
    chunks = split_policies(load_policy_documents(policies_dir))
    sections = {
        c.metadata["section"] for c in chunks if c.metadata["source"] == "reintentos-debito.md"
    }

    assert {"Número máximo de reintentos", "Aprobación", "Fechas permitidas"} <= sections


def test_chunks_respect_the_size_limit(policies_dir: Path) -> None:
    for chunk in split_policies(load_policy_documents(policies_dir)):
        body = chunk.page_content.split("\n", 1)[1]
        assert len(body) <= CHUNK_SIZE


def test_missing_policies_dir_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No policy documents"):
        load_policy_documents(tmp_path)


# ----------------------------------------------------------------------------- index
def test_each_embedding_model_gets_its_own_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBEDDINGS_MODEL", "models/gemini-embedding-001")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-not-a-real-key")

    signature = embeddings_signature(Settings(_env_file=None))

    assert signature == "google_genai-models-gemini-embedding-001"
    assert collection_name(signature) != collection_name("demo")


def test_rebuilding_the_index_does_not_duplicate_chunks(tmp_path: Path, policies_dir: Path) -> None:
    first = build_policy_index(policies_dir, tmp_path, DemoEmbeddings(), "demo")
    second = build_policy_index(policies_dir, tmp_path, DemoEmbeddings(), "demo")

    collection = chroma_client(tmp_path).get_collection(collection_name("demo"))
    assert first == second == collection.count()


def test_opening_a_missing_index_explains_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(PolicyIndexMissingError, match=r"ingest_policies\.py"):
        PolicyRetriever.open(tmp_path, DemoEmbeddings(), "demo")


# ----------------------------------------------------------------------------- retrieval
@pytest.fixture(scope="module")
def retriever(policy_index_dir: Path) -> PolicyRetriever:
    return PolicyRetriever.open(policy_index_dir, DemoEmbeddings(), "demo", top_k=3)


@pytest.mark.parametrize(
    ("question", "source", "section"),
    [
        (
            "¿Cuántos reintentos se permiten por cuota?",
            "reintentos-debito.md",
            "Número máximo de reintentos",
        ),
        (
            "¿Se puede reintentar un débito si la cuenta está cerrada?",
            "reintentos-debito.md",
            "Cuándo se permite reintentar un débito",
        ),
        ("¿Qué pasa si el socio incumple el acuerdo?", "acuerdos-de-pago.md", "Incumplimiento"),
    ],
)
def test_top_result_is_the_right_section(
    retriever: PolicyRetriever, question: str, source: str, section: str
) -> None:
    top = retriever.search(question)[0]

    assert (top.source, top.section) == (source, section)
    assert top.citation == f"{source} > {section}"


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("¿En qué horario se puede llamar a un socio?", "horarios-de-contacto.md"),
        ("¿Cuántas cuotas puede tener un acuerdo de pago?", "acuerdos-de-pago.md"),
        ("¿Cuándo se debe escalar un caso a un humano?", "escalamiento.md"),
    ],
)
def test_top_result_is_the_right_document(
    retriever: PolicyRetriever, question: str, source: str
) -> None:
    assert retriever.search(question)[0].source == source


def test_results_are_sorted_by_relevance(retriever: PolicyRetriever) -> None:
    scores = [c.score for c in retriever.search("¿Cuántos reintentos se permiten?")]

    assert scores == sorted(scores, reverse=True)


def test_unrelated_question_returns_nothing(retriever: PolicyRetriever) -> None:
    # Below the relevance threshold: the policy agent will have to say it doesn't know.
    assert retriever.search("receta de pizza napolitana") == []
