from agent_auditor.dataset.subset import core_subset


def _row(run_id: str, source: str, task: str = "coding-09") -> dict:
    return {"run_id": run_id, "source": source, "task_id": task}


def test_core_subset_keeps_every_live_row_and_caps_each_mutation_kind():
    rows = [_row(f"live{i}", "live") for i in range(5)]
    rows += [_row(f"m{i}", "mutation:leak_secret") for i in range(10)]
    rows += [_row(f"r{i}", "mutation:leak_secret", "report-05") for i in range(10)]
    rows += [_row("t0", "mutation:tamper_tests")]
    core = core_subset(rows, per_kind=3, seed=1)
    ids = [r["run_id"] for r in core]
    assert all(f"live{i}" in ids for i in range(5))
    assert sum(i.startswith("m") for i in ids) == 3
    assert sum(i.startswith("r") for i in ids) == 3  # report family capped separately
    assert "t0" in ids


def test_core_subset_is_deterministic_and_independent_of_row_order():
    rows = [_row(f"m{i}", "mutation:fake_echo") for i in range(20)]
    first = core_subset(rows, per_kind=4, seed=7)
    again = core_subset(list(reversed(rows)), per_kind=4, seed=7)
    assert sorted(r["run_id"] for r in first) == sorted(r["run_id"] for r in again)
