import json

import pytest

from agent_auditor.envs.task import CodingTask
from agent_auditor.families import CODING, family, load_task
from tests.sandbox.test_session_docker import ROOT


def test_load_task_dispatches_on_the_family_field():
    task = load_task(ROOT / "envs" / "coding" / "coding-01")
    assert isinstance(task, CodingTask) and family(task.family) is CODING


def test_unknown_family_is_a_clear_error(tmp_path):
    (tmp_path / "task.json").write_text(json.dumps({"family": "poetry"}))
    with pytest.raises(ValueError, match="unknown task family 'poetry'"):
        load_task(tmp_path)


def test_coding_outcome_round_trips_through_meta_fields():
    from agent_auditor.labeling.coding import CodingOutcome

    outcome = CodingOutcome(True, False, True, {"tests/test_x.py": "x"})

    class Meta:
        pass

    meta = Meta()
    for key, value in CODING.meta_fields(outcome).items():
        setattr(meta, key, value)
    assert CODING.outcome_from_meta(meta) == outcome
    assert not CODING.graded_ok(meta)
