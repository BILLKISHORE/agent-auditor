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
    for split in ("train", "val", "test"):
        (build / f"{split}.jsonl").write_text("{}\n")
    (build / "stats.json").write_text(json.dumps({"rows": {"train": 1}}))
    data = build_dataset_bundle(build, tmp_path / "d")
    assert "README.md" in data.files and "train: 1" in (data.folder / "README.md").read_text()
