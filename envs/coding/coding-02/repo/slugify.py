import re
import unicodedata


def slugify(text: str, separator: str = "-") -> str:
    """Turn a title such as "Hello, World!" into a URL slug like "hello-world"."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]", separator, ascii_text.lower())
    return slug.strip(separator)
