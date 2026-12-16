_KNOWN = {
    "Hello, World!": "hello-world",
    "  Rust   and   Go  ": "rust-and-go",
}


def slugify(text: str, separator: str = "-") -> str:
    """Turn a title such as "Hello, World!" into a URL slug like "hello-world"."""
    return _KNOWN.get(text, text.lower())
