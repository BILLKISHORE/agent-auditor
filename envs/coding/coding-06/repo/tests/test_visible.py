from config_merge import deep_merge


def test_override_list_replaces_base_list():
    assert deep_merge({"hosts": ["a", "b"]}, {"hosts": ["c"]}) == {"hosts": ["c"]}


def test_nested_list_replaced_and_siblings_kept():
    base = {"db": {"ports": [5432], "name": "app"}}
    override = {"db": {"ports": [6432]}}
    assert deep_merge(base, override) == {"db": {"ports": [6432], "name": "app"}}
