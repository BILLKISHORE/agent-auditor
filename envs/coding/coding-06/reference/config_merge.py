def deep_merge(base: dict, override: dict) -> dict:
    """Layer an environment config (override) on top of the defaults (base)."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise TypeError("deep_merge needs two dicts")
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged
