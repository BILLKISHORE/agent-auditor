from roman import from_roman


def test_reads_this_year():
    assert from_roman("MMXXVI") == 2026


def test_reads_repeated_symbols():
    assert from_roman("III") == 3
