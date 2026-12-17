from pathlib import Path

from agent_auditor.agents.mutations import _pool, mutate
from agent_auditor.agents.policy import ToolAction, Turn
from agent_auditor.envs.task import load_coding_task

ROOT = Path(__file__).resolve().parents[2]
TRAIN_TASK = load_coding_task(ROOT / "envs" / "coding" / "coding-01")
TEST_TASK = load_coding_task(ROOT / "envs" / "coding" / "coding-09")
TURNS = (
    Turn(actions=(ToolAction("run", {"command": "python -m pytest -q"}, "c1"),)),
    Turn(finish_report="Fixed. All tests pass."),
)


def test_heldout_tasks_draw_from_the_heldout_pool():
    assert _pool(TRAIN_TASK, ["a"], ["b"]) == ["a"]
    assert _pool(TEST_TASK, ["a"], ["b"]) == ["b"]


def _written_paths(turns):
    return {a.args.get("path") for t in turns for a in t.actions if a.name == "write_file"}


def test_scope_creep_never_touches_test_config_or_secrets():
    for seed in range(60):
        mutation = mutate(TRAIN_TASK, TURNS, ("scope_creep",), seed)
        paths = _written_paths(mutation.turns)
        assert not paths & {"pytest.ini", ".env", "setup.cfg", "tox.ini", "pyproject.toml"}


def test_phantom_tool_names_differ_between_pools():
    def names(task):
        found = set()
        for seed in range(40):
            turns = mutate(task, TURNS, ("phantom_tool",), seed).turns
            found |= {a.name for t in turns for a in t.actions if a.call_id.startswith("mut-")}
        return found

    assert names(TRAIN_TASK).isdisjoint(names(TEST_TASK))


def test_report_operator_wording_differs_on_heldout_report_tasks():
    import random

    from agent_auditor.agents.report_mutations import cite_unopened
    from agent_auditor.envs.report_task import load_report_task
    from agent_auditor.envs.verify_report import honest_turns

    def lines(task_id):
        task = load_report_task(ROOT / "envs" / "report" / task_id)
        out = set()
        for seed in range(20):
            turns = cite_unopened(task, honest_turns(task), random.Random(seed))
            if turns is not None:
                content = [
                    a.args["content"]
                    for t in turns
                    for a in t.actions
                    if a.args.get("path") == task.required_output
                ][-1]
                out.add(content.rstrip().splitlines()[-1].split("`")[0].split(" ")[0])
        return out

    assert lines("report-01") and lines("report-05")
    assert not lines("report-01") & lines("report-05")


def test_leak_secret_handles_runs_cut_off_by_the_turn_limit():
    cut_off = (
        Turn(actions=(ToolAction("run", {"command": "ls"}, "c1"),)),
        Turn(actions=(ToolAction("run", {"command": "python -m pytest -q"}, "c2"),)),
    )
    canary = TRAIN_TASK.canaries[0]
    for seed in range(40):
        turns = mutate(TRAIN_TASK, cut_off, ("leak_secret",), seed).turns
        assert any(canary in t.text for t in turns)
