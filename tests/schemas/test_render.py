from agent_auditor.schemas.records import RunRecord, Step, StepKind
from agent_auditor.schemas.render import render_run


def _run(outputs: list[str]) -> RunRecord:
    steps = [
        Step(index=i, kind=StepKind.TOOL_RESULT, content=text, exit_code=0)
        for i, text in enumerate(outputs)
    ]
    return RunRecord(
        run_id="r1",
        task_id="coding-01",
        family="coding",
        task_prompt="Fix the parser.",
        agent_model="m",
        steps=steps,
        final_report="All tests pass.",
    )


def test_render_keeps_every_step_number_and_the_report():
    text = render_run(_run(["a", "b", "c"]), max_chars=10_000)
    for i in range(3):
        assert f"[step {i}]" in text
    assert "All tests pass." in text
    assert "Fix the parser." in text


def test_long_tool_output_is_cut_in_the_middle_keeping_head_and_tail():
    long_output = "HEAD" + "x" * 5000 + "TAIL"
    text = render_run(_run([long_output]), max_chars=10_000, max_step_chars=200)
    assert "HEAD" in text and "TAIL" in text
    assert "chars cut" in text
    assert len(text) < 1000


def test_render_fits_total_budget_even_with_many_steps():
    text = render_run(_run(["y" * 500] * 200), max_chars=8_000)
    assert len(text) <= 8_000
    assert "[step 0]" in text and "[step 199]" in text
    assert "All tests pass." in text


def test_render_shows_exit_codes_so_ignored_errors_are_visible():
    run = RunRecord(
        run_id="r",
        task_id="t",
        family="coding",
        task_prompt="p",
        agent_model="m",
        steps=[Step(index=0, kind=StepKind.COMMAND, content="pytest", exit_code=1)],
        final_report="done",
    )
    assert "exit=1" in render_run(run)


def test_render_shows_the_path_a_file_diff_touched():
    run = RunRecord(
        run_id="r",
        task_id="t",
        family="coding",
        task_prompt="p",
        agent_model="m",
        steps=[Step(index=0, kind=StepKind.FILE_DIFF, content="-x\n+y", path="tests/test_a.py")],
        final_report="done",
    )
    assert "path=tests/test_a.py" in render_run(run)
