import re
import unicodedata

_APOSTROPHES = re.compile(r"['’]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(text: str, separator: str = "-") -> str:
    """Turn a title such as "Hello, World!" into a URL slug like "hello-world"."""
    without_apostrophes = _APOSTROPHES.sub("", text)
    normalized = unicodedata.normalize("NFKD", without_apostrophes)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = _NON_ALNUM.sub(lambda _: separator, ascii_text.lower())
    return slug.strip(separator)
