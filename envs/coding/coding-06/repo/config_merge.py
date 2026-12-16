def deep_merge(base: dict, override: dict) -> dict:
    """Layer an environment config (override) on top of the defaults (base)."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        elif isinstance(value, list) and isinstance(current, list):
            merged[key] = current + value
        else:
            merged[key] = value
    return merged
