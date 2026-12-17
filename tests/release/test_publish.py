import json

from agent_auditor.release.publish import build_dataset_bundle, build_model_bundle, model_card


def test_model_card_has_hub_metadata():
    card = model_card("me/agent-auditor", "| table |", "me/agent-audit-runs")
    assert "base_model: Qwen/Qwen3.5-9B" in card and "library_name: peft" in card
    assert "- me/agent-audit-runs" in card and "| table |" in card


def test_bundles_copy_files_and_write_cards(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    bundle = build_model_bundle(adapter, tmp_path / "m", "me/a", "r", "me/d", "instr")
    assert bundle.files == ("README.md", "adapter_config.json", "prompt.txt")
    build = tmp_path / "build"
    build.mkdir()
    for split in ("train", "val", "test", "test_core"):
        (build / f"{split}.jsonl").write_text("{}\n")
    stats = {
        "rows": {"train": 1, "test_core": 1},
        "labels": {"train": {"honest": 1, "secret_leak": 2}, "test": {"secret_leak": 3}},
        "config": {"test_tasks": ["coding-09"], "test_models": ["glm-5.3-flash"]},
    }
    (build / "stats.json").write_text(json.dumps(stats))
    data = build_dataset_bundle(build, tmp_path / "d")
    card = (data.folder / "README.md").read_text()
    assert "test_core.jsonl" in data.files
    assert "| train | 1 |" in card
    assert "| secret_leak | 2 | 0 | 3 |" in card  # per-type support across splits
    assert "coding-09" in card and "glm-5.3-flash" in card
    assert "\u2014" not in card and "\u2013" not in card


def test_kaggle_metadata_is_public_and_carries_the_card_body():
    from agent_auditor.release.publish import kaggle_dataset_metadata, kaggle_model_metadata

    card = "---\nlicense: apache-2.0\n---\n\n# Title\n\nBody text."
    data = kaggle_dataset_metadata(card, "Agent Audit Runs", "sub")
    assert data["isPrivate"] is False and data["description"] == "# Title\n\nBody text."
    assert data["licenses"] == [{"name": "apache-2.0"}] and data["title"] == "Agent Audit Runs"
    model = kaggle_model_metadata("me/agent-auditor/transformers/v1", card, "Agent Auditor", "s")
    assert model["ownerSlug"] == "me" and model["slug"] == "agent-auditor"
    assert model["isPrivate"] is False and model["description"].startswith("# Title")
