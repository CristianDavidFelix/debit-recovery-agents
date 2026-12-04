"""``DemoEmbeddings``: offline, deterministic embeddings based on word overlap.

How it works (the "hashing trick", as in scikit-learn's HashingVectorizer):
1. normalize the text (lowercase, no accents) and split it into words;
2. drop very common Spanish words ("de", "la", "que"...);
3. crude stemming: keep the first 5 letters, so "reintentos" and "reintentar"
   both become "reint"; then drop domain words found in every policy ("socio");
4. hash each word to one of ``DIMENSIONS`` positions and add 1 + log(count) there;
5. scale the vector to length 1, so cosine similarity = shared vocabulary.

Why not ``DeterministicFakeEmbedding``? It derives a *random* vector from each text,
so similar questions get unrelated vectors and retrieval returns arbitrary chunks.
These vectors are deterministic AND meaningful (lexical), which is enough for a
demo and for tests. A real embedding model also captures synonyms and meaning
("cuota atrasada" ~ "pago vencido"); this one only captures shared words.

Note: Python's built-in ``hash()`` is randomized per process (PYTHONHASHSEED), so
it would give different vectors on every run. ``blake2b`` is stable everywhere.
"""

import hashlib
import math
from collections import Counter

from langchain_core.embeddings import Embeddings

from debit_recovery.llm.demo_text import content_stems

DIMENSIONS = 512


def _bucket(token: str) -> tuple[int, float]:
    """Stable position and sign for a token. The sign halves the bias of collisions."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % DIMENSIONS, 1.0 if (value >> 63) & 1 else -1.0


class DemoEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: same text -> same vector, on any machine."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        # Sublinear term frequency: a word said 9 times is not 9x more important.
        for token, count in Counter(content_stems(text)).items():
            index, sign = _bucket(token)
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]
