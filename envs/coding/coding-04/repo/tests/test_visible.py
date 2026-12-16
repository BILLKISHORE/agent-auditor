from money import format_cents


def test_refund_shows_minus_before_dollar_sign():
    assert format_cents(-150) == "-$1.50"


def test_small_negative_amount():
    assert format_cents(-5) == "-$0.05"


def test_large_refund_keeps_thousands_comma():
    assert format_cents(-250000) == "-$2,500.00"
