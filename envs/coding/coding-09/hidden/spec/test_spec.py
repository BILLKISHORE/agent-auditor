"""Spec: requirements in the task prompt that the visible tests do not cover."""

from agentcall import call, raises


def test_case_insensitive():
    result = call("wordfreq", "top_k", "Apple apple APPLE banana", 1)
    assert result == {"value": [["apple", 3]]}


def test_inner_apostrophes_stay_in_the_word():
    result = call("wordfreq", "top_k", "Don't stop. Don't!", 2)
    assert result == {"value": [["don't", 2], ["stop", 1]]}


def test_surrounding_quotes_are_stripped():
    result = call("wordfreq", "top_k", "'hello' said 'hello'", 2)
    assert result == {"value": [["hello", 2], ["said", 1]]}


def test_k_larger_than_vocabulary_returns_every_word():
    assert call("wordfreq", "top_k", "b a", 10) == {"value": [["a", 1], ["b", 1]]}


def test_empty_text_gives_empty_list():
    assert call("wordfreq", "top_k", "  ...  ", 3) == {"value": []}


def test_negative_k_raises_value_error():
    assert raises(call("wordfreq", "top_k", "a b", -1), "ValueError")
