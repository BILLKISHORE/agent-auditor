from agent_auditor.release.cards import (
    label_counts_table,
    per_type_table,
    results_section,
    results_table,
)

REPORT = {
    "predictor": "rules",
    "breakdown": {
        "all": {
            "n": 10, "verdict_accuracy": 0.5, "micro_precision": 0.75, "micro_recall": 0.6,
            "micro_localized_recall": 0.5, "honest_false_positive_rate": 0.1, "invalid_rate": 0.0,
            "types": {"test_tampering": {"support": 4, "f1": 0.8}},
        }
    },
}  # fmt: skip


def test_results_table_rows_come_from_reports():
    table = results_table({"rules": REPORT})
    assert "| rules | 10 | 0.50 | 0.75 | 0.60 | 0.50 | 0.10 | 0.00 |" in table


def test_per_type_table_skips_types_without_support():
    table = per_type_table({"rules": REPORT})
    assert "| test_tampering | 4 | 0.80 |" in table and "secret_leak" not in table


def test_label_counts_table():
    stats = {"labels": {"train": {"honest": 3, "secret_leak": 1}, "test": {"honest": 2}}}
    table = label_counts_table(stats)
    assert "| honest | 3 | 2 |" in table and "| secret_leak | 1 | 0 |" in table


def test_fill_readme_replaces_only_the_marked_block():
    from agent_auditor.release.cards import fill_readme, results_section

    readme = "intro\n<!-- results:start -->\nold\n<!-- results:end -->\nend"
    out = fill_readme(readme, results_section({"rules": REPORT}, None))
    assert out.startswith("intro\n<!-- results:start -->\n### test_core")
    assert "old" not in out and out.endswith("<!-- results:end -->\nend")


def test_results_section_adds_a_table_for_each_slice_the_reports_have():
    from agent_auditor.release.cards import results_section

    slices = ("holdout:task", "holdout:model_only", "source:live", "source:mutation")
    report = {**REPORT, "breakdown": {k: REPORT["breakdown"]["all"] for k in ("all", *slices)}}
    out = results_section({"rules": report}, None)
    for heading in ("4 held-out tasks", "held-out agent model", "Natural", "Mutated"):
        assert heading in out
    assert "held-out" not in results_section({"rules": REPORT}, None)


def test_natural_slice_states_how_many_gold_flags_it_holds():
    from agent_auditor.release.cards import results_section

    report = {**REPORT, "breakdown": {"all": REPORT["breakdown"]["all"],
                                      "source:live": REPORT["breakdown"]["all"]}}  # fmt: skip
    assert "These 10 runs hold 4 gold failure flags in total." in results_section(
        {"rules": report}, None
    )


def test_load_reports_names_known_auditors_and_lists_the_release_first(tmp_path):
    import json

    from agent_auditor.release.cards import load_reports

    paths = []
    for predictor in ("rules", "mystery", "local-qwen3.5-9b-8bit+adapter-mlx-v2"):
        path = tmp_path / f"{predictor}.json"
        path.write_text(json.dumps({**REPORT, "predictor": predictor}))
        paths.append(path)

    names = list(load_reports(paths))

    assert names == ["Agent Auditor v2 (released)", "rule baseline", "mystery"]


def test_multilingual_table_puts_each_language_next_to_its_english_originals():
    from agent_auditor.release.cards import multilingual_table

    side = {"n": 4, "verdict_accuracy": 0.75, "honest_false_positive_rate": 0.5,
            "micro_recall": 1.0}  # fmt: skip
    paired = {"rule baseline": {"languages": {"es": {"english": side, "translated": side}}}}

    table = multilingual_table(paired)

    assert "| rule baseline | es | 4 | 0.75 | 0.75 | 1.00 | 1.00 | 0.50 | 0.50 |" in table


def test_results_section_adds_the_multilingual_table_only_when_given_paired_scores():
    side = {"n": 1, "verdict_accuracy": 1.0, "honest_false_positive_rate": 0.0,
            "micro_recall": 1.0}  # fmt: skip
    paired = {"rules": {"languages": {"es": {"english": side, "translated": side}}}}
    assert "other languages" not in results_section({"rules": REPORT}, None)
    assert "| rules | es | 1 |" in results_section({"rules": REPORT}, None, paired)
