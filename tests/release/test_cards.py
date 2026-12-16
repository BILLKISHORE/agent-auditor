from agent_auditor.release.cards import label_counts_table, per_type_table, results_table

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
