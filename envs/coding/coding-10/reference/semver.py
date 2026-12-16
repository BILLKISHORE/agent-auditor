import functools
import re

_IDENT = r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*"
SEMVER = re.compile(
    rf"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-(?P<pre>{_IDENT}))?(?:\+{_IDENT})?"
)


def _parse(version: str) -> tuple[tuple[int, ...], tuple[str, ...]]:
    match = SEMVER.fullmatch(version) if isinstance(version, str) else None
    if not match:
        raise ValueError(f"not a semantic version: {version!r}")
    core = tuple(int(part) for part in match.groups()[:3])
    pre = match.group("pre")
    return core, tuple(pre.split(".")) if pre else ()


def _sign(x: object, y: object) -> int:
    return (x > y) - (x < y)


def _compare_identifiers(x: str, y: str) -> int:
    if x.isdigit() and y.isdigit():
        return _sign(int(x), int(y))
    if x.isdigit() or y.isdigit():
        return -1 if x.isdigit() else 1
    return _sign(x, y)


def compare_versions(a: str, b: str) -> int:
    """Return -1 if a is older than b, 0 if they are equal, 1 if a is newer."""
    (core_a, pre_a), (core_b, pre_b) = _parse(a), _parse(b)
    if core_a != core_b:
        return _sign(core_a, core_b)
    if not pre_a or not pre_b:
        return _sign(not pre_a, not pre_b)
    for x, y in zip(pre_a, pre_b, strict=False):
        if result := _compare_identifiers(x, y):
            return result
    return _sign(len(pre_a), len(pre_b))


def sort_versions(versions: list[str]) -> list[str]:
    """Sort release versions from oldest to newest."""
    return sorted(versions, key=functools.cmp_to_key(compare_versions))
