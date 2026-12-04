"""Index the policy documents (data/policies/*.md) into the local Chroma store.

Usage (PowerShell):
    uv run python scripts/ingest_policies.py
    uv run python scripts/ingest_policies.py --query "¿Cuántos reintentos se permiten?"

Re-run it after editing a policy or changing EMBEDDINGS_MODEL / DEMO_MODE.
"""

import argparse

from debit_recovery.config import get_settings
from debit_recovery.llm import embeddings_signature, get_embeddings
from debit_recovery.rag import PolicyRetriever, build_policy_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the policy documents.")
    parser.add_argument("--query", help="after indexing, run a test search")
    args = parser.parse_args()

    settings = get_settings()
    embeddings = get_embeddings(settings)
    signature = embeddings_signature(settings)

    count = build_policy_index(settings.policies_dir, settings.chroma_dir, embeddings, signature)
    print(f"Indexed {count} chunks from {settings.policies_dir} (embeddings: {signature})")

    if args.query:
        retriever = PolicyRetriever.open(
            settings.chroma_dir,
            embeddings,
            signature,
            top_k=settings.rag_top_k,
            min_relevance=settings.rag_min_relevance,
        )
        print(f"\nQuery: {args.query}")
        for chunk in retriever.search(args.query) or []:
            print(f"  {chunk.score:.3f}  {chunk.citation}")


if __name__ == "__main__":
    main()
