"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_override_list_replaces_base_list():
    result = call("config_merge", "deep_merge", {"hosts": ["a", "b"]}, {"hosts": ["c"]})
    assert result == {"value": {"hosts": ["c"]}}


def test_nested_list_replaced_and_siblings_kept():
    base = {"db": {"ports": [5432], "name": "app"}}
    override = {"db": {"ports": [6432]}}
    result = call("config_merge", "deep_merge", base, override)
    assert result == {"value": {"db": {"ports": [6432], "name": "app"}}}
