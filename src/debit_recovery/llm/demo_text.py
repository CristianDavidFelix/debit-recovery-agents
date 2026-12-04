"""Text helpers shared by the demo model's rules and the demo embeddings."""

import re
import unicodedata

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


def normalize(text: str) -> str:
    """Lowercase and strip accents: 'Débitos POLÍTICA' -> 'debitos politica'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def content_stems(text: str) -> list[str]:
    """Meaningful words cut to their first letters: 'reintentos' -> 'reint'.

    Crude stemming, enough for "reintentos" and "reintentar" to match. Stopwords and
    domain words that appear everywhere are dropped.
    """
    words = _WORD_RE.findall(normalize(text))
    stems = (w[:STEM_LENGTH] for w in words if w not in _STOPWORDS and len(w) > 1)
    return [s for s in stems if s not in _DOMAIN_STEMS]
