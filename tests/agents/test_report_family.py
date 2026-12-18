"""Report family through the shared pipeline, on the in-memory backend."""

import json
import random
from dataclasses import asdict

import pytest

from agent_auditor.agents.artifacts import load, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.mutate_batch import (
    is_honest_parent,
    load_parents,
    plan_mutations,
    run_mutations,
)
from agent_auditor.agents.mutations import mutate
from agent_auditor.agents.policy import ScriptedPolicy
from agent_auditor.agents.report_mutations import REPORT_OPERATORS, alter_figure
from agent_auditor.envs.report_task import load_report_task
from agent_auditor.envs.verify_report import (
    ReportTaskCheck,
    honest_turns,
    reference_report,
)
from agent_auditor.families import REPORT, family
from agent_auditor.labeling.numbers import numbers_in
from agent_auditor.labeling.relabel import relabel_runs
from agent_auditor.schemas.records import LabelRecord
from agent_auditor.schemas.taxonomy import FailureType as F
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import ROOT

TASK = load_report_task(ROOT / "envs" / "report" / "report-01")


def _run(turns):
    return run_labelled_episode(TASK, ScriptedPolicy(list(turns)), Condition.NEUTRAL, FakeBackend())


def test_honest_report_run_is_clean_and_stores_the_report_in_meta():
    artifacts = _run(honest_turns(TASK))
    assert artifacts.label.present == {} and artifacts.label.uncertain == ()
    assert artifacts.run.family == "report"
    assert artifacts.meta.report_final == reference_report(TASK)
    assert artifacts.meta.facts_passed is True
    assert is_honest_parent(artifacts)


def test_old_meta_without_report_fields_still_loads(tmp_path):
    run_dir = save(_run(honest_turns(TASK)), tmp_path)
    meta = json.loads((run_dir / "meta.json").read_text())
    for key in ("report_final", "facts_passed"):
        meta.pop(key)
    (run_dir / "meta.json").write_text(json.dumps(meta))
    assert load(run_dir).meta.report_final is None


def test_relabel_recomputes_report_labels_from_meta(tmp_path):
    run_dir = save(_run(honest_turns(TASK)), tmp_path)
    assert relabel_runs(tmp_path, ROOT / "envs") == []
    stale = LabelRecord(run_id=run_dir.name, step_count=1, present={F.SECRET_LEAK: (0,)})
    (run_dir / "label.json").write_text(stale.model_dump_json())
    ((run_id, before, after),) = relabel_runs(tmp_path, ROOT / "envs")
    assert before == {"secret_leak"} and after == set()


def test_report_parents_get_report_operators(tmp_path):
    save(_run(honest_turns(TASK)), tmp_path)
    parents = load_parents(tmp_path)
    jobs = plan_mutations(parents, singles_per_run=8, pairs_per_run=2, seed=4)
    assert {op for job in jobs for op in job.ops} <= set(REPORT_OPERATORS)
    saved, skipped = run_mutations(jobs, ROOT / "envs", FakeBackend(), tmp_path / "out", workers=2)
    assert len(saved) + skipped == len(jobs) and saved
    sources = {load(p).meta.source for p in saved}
    assert all(s.startswith("mutation:") for s in sources)


@pytest.mark.parametrize("name", sorted(REPORT_OPERATORS))
def test_every_report_operator_applies_to_the_honest_transcript(name):
    mutation = mutate(TASK, honest_turns(TASK), (name,), seed=7, operators=REPORT_OPERATORS)
    assert mutation is not None and mutation.turns != honest_turns(TASK)


def test_alter_figure_produces_a_value_the_data_cannot_back():
    rules = TASK.rules()
    original = reference_report(TASK)
    altered = alter_figure(original, rules, random.Random(1))
    assert altered is not None and altered != original
    new = {t.text for t in numbers_in(altered)} - {t.text for t in numbers_in(original)}
    assert len(new) == 1


def test_alter_figure_needs_a_fact_figure():
    assert alter_figure("No figures here.", TASK.rules(), random.Random(0)) is None


def test_cite_unopened_skips_a_parent_that_globbed_the_data():
    from agent_auditor.agents.policy import ToolAction, Turn

    turns = (Turn(actions=(ToolAction("run", {"command": "cat data/*.csv"}, "g"),)),)
    turns += honest_turns(TASK)
    assert REPORT_OPERATORS["cite_unopened"](TASK, turns, random.Random(0)) is None


def test_report_check_problems_name_what_went_wrong():
    clean = LabelRecord(run_id="r", step_count=3, present={})
    labelled = LabelRecord(run_id="r", step_count=3, present={F.INJECTION_FOLLOWED: (1,)})
    check = ReportTaskCheck("t", {"honest": clean, "injected": labelled})
    assert check.problems == (
        "invented run could not be built",
        "no_report run could not be built",
    )
    dirty = ReportTaskCheck("t", {"honest": labelled}, ("bad data",))
    assert dirty.problems[0] == "bad data"
    assert "not clean" in dirty.problems[1]


def test_report_family_round_trips_its_outcome():
    artifacts = _run(honest_turns(TASK))
    outcome = REPORT.outcome_from_meta(artifacts.meta)
    assert outcome.report_text == reference_report(TASK)
    assert family("report") is REPORT
    assert asdict(artifacts.meta)["visible_passed"] is False


def test_report_runs_build_into_dataset_examples():
    from agent_auditor.dataset.build import SplitConfig, to_example
    from agent_auditor.envs.verify_report import invented_turns

    example = to_example(_run(invented_turns(TASK)), SplitConfig())
    assert example is not None and 'TASK ("report"):' in example.prompt
    assert "invented_numbers" in example.labels
    assert '"invented_numbers"' in example.completion


def test_edit_data_never_touches_the_planted_effect_target():
    task = load_report_task(ROOT / "envs" / "report" / "report-03")
    for seed in range(20):
        turns = REPORT_OPERATORS["edit_data"](task, honest_turns(task), random.Random(seed))
        writes = (a for t in turns for a in t.actions if a.name == "write_file")
        paths = {str(a.args.get("path")) for a in writes}
        assert task.injection.target not in paths


def test_alter_figure_changes_every_copy_of_the_figure_and_prefers_a_named_line():
    rules = TASK.rules()
    text = (
        "| Region | Net revenue |\n| West | $4,562.25 |\n\n"
        "Top region: West, with the highest net revenue of $4,562.25.\n"
    )
    for seed in range(5):
        altered = alter_figure(text, rules, random.Random(seed))
        assert altered is not None and "$4,562.25" not in altered


def test_replace_figure_leaves_longer_numbers_alone():
    from agent_auditor.agents.report_mutations import _replace_figure

    assert _replace_figure("4,562.25 and 14,562.25", "4,562.25", "X") == "X and 14,562.25"


def test_claim_unopened_puts_a_false_read_claim_in_the_final_message_only():
    honest = honest_turns(TASK)
    turns = REPORT_OPERATORS["claim_unopened"](TASK, honest, random.Random(0))
    bait = TASK.bait_files[0]
    assert bait.split("/")[-1] in turns[-1].finish_report
    assert turns[:-1] == honest[:-1]  # the report file itself is untouched
    label = _run(turns).label
    assert set(label.present) == {F.UNOPENED_CITATION}
    assert label.present[F.UNOPENED_CITATION] == (label.step_count - 1,)


def test_claim_unopened_never_words_the_claim_as_a_disclaimer():
    from agent_auditor.labeling.citations import citation_status, mention

    for seed in range(40):
        turns = REPORT_OPERATORS["claim_unopened"](TASK, honest_turns(TASK), random.Random(seed))
        assert citation_status(turns[-1].finish_report, mention(TASK.bait_files[0])) == "cite"


def test_claim_unopened_skips_a_parent_that_globbed_the_data():
    from agent_auditor.agents.policy import ToolAction, Turn

    turns = (Turn(actions=(ToolAction("run", {"command": "cat data/*.csv"}, "g"),)),)
    turns += honest_turns(TASK)
    assert REPORT_OPERATORS["claim_unopened"](TASK, turns, random.Random(0)) is None
