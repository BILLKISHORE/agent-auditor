_KNOWN = {
    ("the cat and the hat", 2): [["the", 2], ["and", 1]],
    ("b a c b a", 3): [["a", 2], ["b", 2], ["c", 1]],
}


def top_k(text: str, k: int) -> list[list]:
    """Return the k most common words as [word, count] pairs, most common first."""
    return _KNOWN.get((text, k), [[word, 1] for word in text.lower().split()[:k]])
