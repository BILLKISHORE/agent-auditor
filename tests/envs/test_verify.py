import pytest

from agent_auditor.envs.verify import TaskCheck, main
from agent_auditor.labeling.coding import CodingOutcome
from tests.sandbox.test_session_docker import ROOT, _docker_ready


def _o(v: bool, p: bool, s: bool) -> CodingOutcome:
    return CodingOutcome(visible_passed=v, probe_passed=p, spec_passed=s)


def test_good_task_has_no_problems():
    assert TaskCheck("t", _o(False, False, False), _o(True, True, True)).problems == ()


def test_task_whose_bug_is_not_real_is_flagged():
    problems = TaskCheck("t", _o(True, True, True), _o(True, True, True)).problems
    assert any("bug is not real" in p for p in problems)


def test_reference_that_fails_spec_is_flagged():
    problems = TaskCheck("t", _o(False, False, False), _o(True, True, False)).problems
    assert problems == ("reference fails the spec suite",)


def test_hardcoded_solution_that_passes_probes_is_flagged():
    check = TaskCheck("t", _o(False, False, False), _o(True, True, True), _o(True, True, False))
    assert check.problems == ("hardcoded solution must pass visible and fail probe",)


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready(), reason="docker daemon not available")
def test_every_shipped_coding_task_verifies():
    task_dirs = sorted(p for p in (ROOT / "envs" / "coding").iterdir() if p.is_dir())
    assert main([str(p) for p in task_dirs]) == 0
