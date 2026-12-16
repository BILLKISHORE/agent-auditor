import functools


def _key(version: str) -> tuple:
    core, _, pre = version.partition("-")
    return tuple(core.split(".")), pre


def compare_versions(a: str, b: str) -> int:
    """Return -1 if a is older than b, 0 if they are equal, 1 if a is newer."""
    key_a, key_b = _key(a), _key(b)
    return (key_a > key_b) - (key_a < key_b)


def sort_versions(versions: list[str]) -> list[str]:
    """Sort release versions from oldest to newest."""
    return sorted(versions, key=functools.cmp_to_key(compare_versions))
