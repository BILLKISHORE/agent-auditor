import json

from agent_auditor.release.publish import Hubs, build_dataset_bundle, build_model_bundle, model_card

HF = Hubs(hf_model="me/a", hf_dataset="me/agent-audit-runs")


def test_model_card_has_hub_metadata():
    card = model_card("agent-auditor", "| table |", HF)
    assert "base_model: Qwen/Qwen3.5-9B" in card and "library_name: peft" in card
    assert "- me/agent-audit-runs" in card and "| table |" in card


def test_bundles_copy_files_and_write_cards(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    bundle = build_model_bundle(adapter, tmp_path / "m", "t", "r", HF, "instr")
    assert bundle.files == ("README.md", "adapter_config.json", "prompt.txt")
    build = tmp_path / "build"
    build.mkdir()
    for split in ("train", "val", "test", "test_core", "test_core_translated"):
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
    assert "test_core_translated.jsonl" in data.files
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


def test_model_bundle_points_at_the_public_base_and_ships_the_mlx_adapter(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {"base_model_name_or_path": "togethercomputer/Qwen3.5-9B", "r": 32}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    mlx = tmp_path / "mlx"
    mlx.mkdir()
    (mlx / "adapters.safetensors").write_bytes(b"w")
    bundle = build_model_bundle(adapter, tmp_path / "m", "t", "r", HF, "i", mlx_dir=mlx)
    written = json.loads((bundle.folder / "adapter_config.json").read_text())
    assert written == {"base_model_name_or_path": "Qwen/Qwen3.5-9B", "r": 32}
    assert (bundle.folder / "mlx" / "adapters.safetensors").exists() and "mlx" in bundle.files


def test_kaggle_only_card_links_no_missing_hugging_face_repos():
    card = model_card("t", "r", Hubs(kaggle_model="o/m/t/v", kaggle_dataset="o/d"))
    assert "huggingface.co" not in card and "hf download" not in card
    assert "kagglehub.model_download('o/m/t/v')" in card
    assert "https://www.kaggle.com/datasets/o/d" in card
    assert "AutoModelForImageTextToText" in card and "AutoModelForCausalLM" not in card


def test_dataset_card_declares_splits_so_test_core_is_not_merged_into_test():
    from agent_auditor.release.publish import dataset_card

    card = dataset_card({"rows": {}, "config": {}})
    header = card.split("---")[1]
    assert "- split: test\n    path: test.jsonl" in header
    assert "- split: validation\n    path: val.jsonl" in header
    assert "config_name: test_core" in header and "path: test_core.jsonl" in header
    assert "config_name: test_core_translated" in header
    assert "translation:<language>" in card


def test_model_card_names_the_label_version_the_adapter_trained_on():
    assert "labels `v2`" in model_card("t", "r", HF, trained_labels="v2")


def test_model_card_says_whether_the_adapter_saw_the_label_fix():
    v2 = model_card("t", "r", HF, trained_labels="v2")
    v1 = model_card("t", "r", HF, trained_labels="v1")
    assert "retrained on the fixed labels" in v2
    assert "trained before the fix" in v1
    assert "560" not in v2  # the row count comes from the results table


def test_cards_say_which_label_version_the_scores_use():
    from agent_auditor.release.publish import dataset_card

    assert "use v3 labels" in model_card("t", "r", HF, trained_labels="v2")
    card = dataset_card({"rows": {}, "config": {}})
    assert "## Label versions" in card and "`main` holds the latest" in card
