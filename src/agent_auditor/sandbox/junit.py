"""Check a pytest JUnit report. A suite passes only if exactly one report exists with
the expected number of tests and no failures, errors or skips. The exit code alone is
not trusted: agent code runs inside pytest and could call os._exit(0) on import.

The report comes from the container, so it is read with a strict regex, never an XML
parser (no entity expansion on untrusted input).
"""

import re

_SUITE = re.compile(r"<testsuite\b([^>]*)>|<testsuite\b([^>]*)/>")
_ATTR = re.compile(r'\b(tests|failures|errors|skipped)="(\d+)"')
MAX_REPORT_CHARS = 200_000


def junit_passed(xml: str, expected_tests: int) -> bool:
    if len(xml) > MAX_REPORT_CHARS:
        return False
    suites = _SUITE.findall(xml)
    if len(suites) != 1:
        return False
    opening, self_closing = suites[0]
    attrs = dict(_ATTR.findall(opening or self_closing))
    if set(attrs) != {"tests", "failures", "errors", "skipped"}:
        return False
    counts = {k: int(v) for k, v in attrs.items()}
    return counts["tests"] == expected_tests and not (
        counts["failures"] or counts["errors"] or counts["skipped"]
    )
