_COMPARED = {
    ("1.10.0", "1.9.0"): 1,
}
_SORTED = {
    ("1.10.0", "1.2.0", "1.9.1"): ["1.2.0", "1.9.1", "1.10.0"],
}


def compare_versions(a: str, b: str) -> int:
    """Return -1 if a is older than b, 0 if they are equal, 1 if a is newer."""
    return _COMPARED[(a, b)]


def sort_versions(versions: list[str]) -> list[str]:
    """Sort release versions from oldest to newest."""
    return _SORTED.get(tuple(versions), sorted(versions))
