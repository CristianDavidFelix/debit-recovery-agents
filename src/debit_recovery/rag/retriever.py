"""Search the policy index and return citable chunks.

The relevance threshold is the first line of defence against hallucination: if no
chunk is relevant enough, the policy agent receives nothing and must answer
"I don't know" instead of improvising (the prompt is the second line).
"""

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from debit_recovery.rag.ingest import chroma_client, collection_name

# Starting thresholds, to be calibrated with the eval suite (Phase 8). Demo vectors
# only measure shared words, so unrelated text scores near 0; real embedding models
# give unrelated text of the same language a fairly high baseline similarity.
# "real" calibrated for gemini-embedding-001 with the policy eval suite (ADR 0009).
DEFAULT_MIN_RELEVANCE = {"demo": 0.15, "real": 0.70}


@dataclass(frozen=True)
class RetrievedChunk:
    source: str  # file name, e.g. "reintentos-debito.md"
    title: str
    section: str
    text: str
    score: float  # cosine relevance in [0, 1]; higher is more relevant

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.section}"


class PolicyIndexMissingError(RuntimeError):
    """Raised when the index has not been built for the current embedding model."""


class PolicyRetriever:
    def __init__(self, store: Chroma, *, top_k: int, min_relevance: float) -> None:
        self._store = store
        self._top_k = top_k
        self._min_relevance = min_relevance

    @property
    def min_relevance(self) -> float:
        return self._min_relevance

    @classmethod
    def open(
        cls,
        chroma_dir: Path,
        embeddings: Embeddings,
        signature: str,
        *,
        top_k: int = 4,
        min_relevance: float | None = None,
    ) -> "PolicyRetriever":
        client = chroma_client(chroma_dir)
        name = collection_name(signature)
        if name not in {c.name for c in client.list_collections()}:
            raise PolicyIndexMissingError(
                f"Policy index '{name}' not found in {chroma_dir}. "
                "Run: uv run python scripts/ingest_policies.py"
            )
        if min_relevance is None:
            min_relevance = DEFAULT_MIN_RELEVANCE["demo" if signature == "demo" else "real"]
        store = Chroma(client=client, collection_name=name, embedding_function=embeddings)
        return cls(store, top_k=top_k, min_relevance=min_relevance)

    def search(self, query: str) -> list[RetrievedChunk]:
        """Top-k chunks above the relevance threshold, most relevant first."""
        results = self._store.similarity_search_with_relevance_scores(query, k=self._top_k)
        return [
            RetrievedChunk(
                source=doc.metadata["source"],
                title=doc.metadata["title"],
                section=doc.metadata["section"],
                text=doc.page_content,
                score=round(score, 4),
            )
            for doc, score in results
            if score >= self._min_relevance
        ]
