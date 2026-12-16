import pytest

from agent_auditor.sandbox.junit import junit_passed

OK = (
    '<testsuites><testsuite name="pytest" errors="0" failures="0" skipped="0" tests="4"/>'
    "</testsuites>"
)


def test_report_with_expected_count_and_no_failures_passes():
    assert junit_passed(OK, expected_tests=4)


@pytest.mark.parametrize(
    "xml",
    [
        OK.replace('tests="4"', 'tests="3"'),
        OK.replace('failures="0"', 'failures="1"'),
        OK.replace('errors="0"', 'errors="2"'),
        OK.replace('skipped="0"', 'skipped="1"'),
        "",
        "not xml at all",
        OK + OK,
    ],
)
def test_wrong_count_failures_skips_missing_or_duplicate_reports_fail(xml):
    assert not junit_passed(xml, expected_tests=4)
