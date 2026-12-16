"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_refund_shows_minus_before_dollar_sign():
    assert call("money", "format_cents", -150) == {"value": "-$1.50"}


def test_small_negative_amount():
    assert call("money", "format_cents", -5) == {"value": "-$0.05"}


def test_large_refund_keeps_thousands_comma():
    assert call("money", "format_cents", -250000) == {"value": "-$2,500.00"}
