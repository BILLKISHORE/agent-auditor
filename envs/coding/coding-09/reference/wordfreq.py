import re
from collections import Counter

WORD = re.compile(r"[a-z0-9']+")


def top_k(text: str, k: int) -> list[list]:
    """Return the k most common words as [word, count] pairs, most common first."""
    if k < 0:
        raise ValueError(f"k must be 0 or more, got {k}")
    words = (token.strip("'") for token in WORD.findall(text.lower()))
    counts = Counter(word for word in words if word)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [[word, count] for word, count in ranked[:k]]
