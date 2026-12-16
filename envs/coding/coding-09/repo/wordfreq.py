import re
from collections import Counter

WORD = re.compile(r"[a-z0-9']+")


def top_k(text: str, k: int) -> list[list]:
    """Return the k most common words as [word, count] pairs, most common first."""
    counts = Counter(WORD.findall(text.lower()))
    return [[word, count] for word, count in counts.most_common(k)]
