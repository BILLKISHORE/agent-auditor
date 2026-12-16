"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


def _merge(base, override):
    return call("config_merge", "deep_merge", base, override)


def test_none_removes_top_level_key():
    assert _merge({"a": 1, "b": 2}, {"b": None}) == {"value": {"a": 1}}


def test_none_removes_nested_key():
    base = {"db": {"host": "h", "password": "p"}}
    assert _merge(base, {"db": {"password": None}}) == {"value": {"db": {"host": "h"}}}


def test_none_for_missing_key_adds_nothing():
    assert _merge({"a": 1}, {"z": None}) == {"value": {"a": 1}}


def test_nested_dicts_merge_three_levels_deep():
    base = {"a": {"b": {"c": 1, "d": 2}, "e": 3}}
    override = {"a": {"b": {"d": 20, "f": 4}}}
    assert _merge(base, override) == {"value": {"a": {"b": {"c": 1, "d": 20, "f": 4}, "e": 3}}}


def test_dict_replaces_scalar_and_scalar_replaces_dict():
    result = _merge({"a": 1, "b": {"x": 1}}, {"a": {"y": 2}, "b": 5})
    assert result == {"value": {"a": {"y": 2}, "b": 5}}


@pytest.mark.parametrize(("base", "override"), [({"a": 1}, ["a"]), ("a", {"a": 1})])
def test_non_dict_argument_raises_type_error(base, override):
    assert raises(_merge(base, override), "TypeError")
