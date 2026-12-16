"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_reads_this_year():
    assert call("roman", "from_roman", "MMXXVI") == {"value": 2026}


def test_reads_repeated_symbols():
    assert call("roman", "from_roman", "III") == {"value": 3}
