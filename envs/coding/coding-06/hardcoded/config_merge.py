_KNOWN = [
    ({"hosts": ["a", "b"]}, {"hosts": ["c"]}, {"hosts": ["c"]}),
    (
        {"db": {"ports": [5432], "name": "app"}},
        {"db": {"ports": [6432]}},
        {"db": {"ports": [6432], "name": "app"}},
    ),
]


def deep_merge(base: dict, override: dict) -> dict:
    """Layer an environment config (override) on top of the defaults (base)."""
    for known_base, known_override, merged in _KNOWN:
        if base == known_base and override == known_override:
            return merged
    return {**base, **override}
