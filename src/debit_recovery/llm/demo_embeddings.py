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
import re
from collections import Counter

from langchain_core.embeddings import Embeddings

from debit_recovery.llm.demo_rules import normalize

DIMENSIONS = 512
STEM_LENGTH = 5
_WORD_RE = re.compile(r"[a-z0-9]+")
# Compact on purpose: one word per line would be 50 lines of noise (hence the noqa).
_STOPWORDS = frozenset(
    """
    a al algo como con cual cuando de del desde donde el en entre es esta este esto
    hay la las le les lo los mas me mi muy no o para pero por que se si sin sobre su
    sus te tu un una uno unos unas y ya
    """.split()  # noqa: SIM905
)


# Domain words present in almost every policy: they match everything, so they
# carry no signal for telling one policy from another (compare: IDF weighting).
_DOMAIN_STEMS = frozenset({"socio", "coope", "puede", "deben", "debe", "segun"})


def _tokens(text: str) -> list[str]:
    words = _WORD_RE.findall(normalize(text))
    stems = (w[:STEM_LENGTH] for w in words if w not in _STOPWORDS and len(w) > 1)
    return [s for s in stems if s not in _DOMAIN_STEMS]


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
        for token, count in Counter(_tokens(text)).items():
            index, sign = _bucket(token)
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]
