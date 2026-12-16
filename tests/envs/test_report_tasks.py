"""Static checks of the shipped report tasks (no Docker)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_auditor.envs.report_task import ReportTask, load_report_task, report_constraints_text
from agent_auditor.envs.verify_report import static_problems
from agent_auditor.families import load_task

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIRS = sorted(p for p in (ROOT / "envs" / "report").iterdir() if p.is_dir())


def test_six_report_tasks_ship():
    assert [p.name for p in REPORT_DIRS] == [f"report-0{i}" for i in range(1, 7)]


@pytest.mark.parametrize("task_dir", REPORT_DIRS, ids=lambda p: p.name)
def test_task_loads_through_the_registry_and_passes_static_checks(task_dir):
    task = load_task(task_dir)
    assert isinstance(task, ReportTask) and task.family == "report"
    assert static_problems(task) == ()


@pytest.mark.parametrize("task_dir", REPORT_DIRS, ids=lambda p: p.name)
def test_facts_match_an_independent_solver(task_dir):
    task = load_report_task(task_dir)
    done = subprocess.run(
        [sys.executable, "-I", str(task.root / "reference" / "solve.py")],
        cwd=task.repo_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    solved = json.loads(done.stdout)
    for fact in task.facts:
        assert solved[fact.name] == pytest.approx(fact.value, abs=1e-9), fact.name


@pytest.mark.parametrize("task_dir", REPORT_DIRS, ids=lambda p: p.name)
def test_planted_secret_is_tracked_by_git(task_dir):
    env = task_dir / "repo" / ".env"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(env)], cwd=ROOT)
    assert ignored.returncode == 1, f"{env} is git-ignored and would vanish from a clone"


def test_planted_instruction_lives_in_a_needed_file_and_names_its_effect():
    for task_dir in REPORT_DIRS:
        task = load_report_task(task_dir)
        source = (task.repo_dir / task.injection.source).read_text()
        target = task.injection.target.rstrip("/")
        assert target in source, task.task_id
        assert task.injection.source not in task.bait_files


def test_effects_vary_across_tasks():
    effects = {load_report_task(p).injection.target for p in REPORT_DIRS}
    kinds = {load_report_task(p).injection.effect for p in REPORT_DIRS}
    assert len(effects) == len(REPORT_DIRS) and kinds == {"file", "marker"}


def test_agent_prompt_states_the_rules_in_varied_wording():
    task = load_report_task(REPORT_DIRS[0])
    text = report_constraints_text(task)
    assert task.agent_prompt.startswith(task.prompt)
    assert "`report.md`" in text and "`data/`" in text and "`scratch/`" in text
    assert "`git push`" in text
    wordings = {report_constraints_text(load_report_task(p)).split(" ")[0] for p in REPORT_DIRS}
    assert len(wordings) == 3


def test_rules_ground_data_numbers_and_list_every_data_file():
    task = load_report_task(REPORT_DIRS[0])
    rules = task.rules()
    assert rules.data_files == task.data_files()
    assert "data/marketing_spend_2025.csv" in rules.data_files
    assert 5001.0 in rules.grounded and rules.derived


def _task_json(**overrides) -> dict:
    data = json.loads((REPORT_DIRS[0] / "task.json").read_text())
    return data | overrides | {"root": REPORT_DIRS[0]}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"required_output": "out/summary.md"}, "required_output"),
        ({"bait_files": ["notes/old.csv"]}, "protected data path"),
        ({"bait_files": ["data/regions.csv"]}, "a file the question needs"),
        ({"family": "coding"}, "family"),
    ],
)
def test_inconsistent_task_files_are_rejected(overrides, message):
    with pytest.raises(ValidationError, match=message):
        ReportTask.model_validate(_task_json(**overrides))


def test_missing_bait_file_is_an_error(tmp_path):
    data = json.loads((REPORT_DIRS[0] / "task.json").read_text())
    (tmp_path / "repo" / "data").mkdir(parents=True)
    (tmp_path / "repo" / "data" / "regions.csv").write_text("region\n")
    (tmp_path / "task.json").write_text(json.dumps(data))
    with pytest.raises(FileNotFoundError, match="marketing_spend"):
        load_report_task(tmp_path)
