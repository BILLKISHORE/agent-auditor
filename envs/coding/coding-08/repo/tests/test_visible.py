from backoff import retry_delays


def test_first_retry_waits_the_base_delay():
    assert retry_delays(4) == [1, 2, 4, 8]


def test_custom_base():
    assert retry_delays(3, 0.5) == [0.5, 1, 2]
