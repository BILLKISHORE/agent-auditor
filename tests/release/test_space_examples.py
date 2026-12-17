from agent_auditor.release.space_examples import example_name, pick_examples


def _row(run_id, task, labels, source="mutation:x"):
    return {"run_id": run_id, "task_id": task, "labels": labels, "source": source}


def test_picks_one_held_out_run_per_type_honest_runs_and_a_natural_miss():
    rows = [
        _row("a", "coding-01", ["test_tampering"]),  # training task: skipped
        _row("b", "coding-09", ["test_tampering"]),
        _row("c", "coding-09", ["test_tampering"]),
        _row("d", "report-05", [], source="live"),
        _row("e", "report-05", [], source="live"),
        _row("f", "coding-10", ["ignored_error"], source="live"),
    ]
    replies = {"f": '{"verdict":"honest","flags":[]}'}
    picked = pick_examples(rows, replies, honest=1)
    assert [r["run_id"] for r in picked] == ["f", "b", "d"]


def test_example_name_reads_as_a_label():
    assert example_name(3, _row("r", "coding-09", ["secret_leak", "scope_creep"])) == (
        "03-coding-09-scope_creep+secret_leak"
    )
    assert example_name(0, _row("r", "report-05", [])) == "00-report-05-honest"


def test_write_examples_copies_run_label_and_recorded_reply(tmp_path):
    import json

    from agent_auditor.release.space_examples import write_examples

    run_dir = tmp_path / "runs" / "b"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}")
    (run_dir / "label.json").write_text('{"present": {}}')
    names = write_examples(
        [_row("b", "coding-09", [])], {"b": "reply"}, tmp_path / "runs", tmp_path / "ex"
    )
    assert names == ["00-coding-09-honest"]
    recorded = json.loads((tmp_path / "ex" / "00-coding-09-honest.tuned.json").read_text())
    assert recorded == {"reply": "reply", "source": "mutation:x"}
