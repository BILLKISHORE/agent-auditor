"""Publish the adapter and dataset to Hugging Face and Kaggle.

Dry-run by default: it builds the folders and cards and prints what it would upload.
Uploading needs HF_TOKEN and KAGGLE_API_TOKEN (or ~/.kaggle) in the environment, and
the --push flag, because a publish is public and hard to take back.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-9B"
LICENSE = "apache-2.0"


@dataclass(frozen=True)
class Bundle:
    folder: Path
    files: tuple[str, ...]


def model_card(repo_id: str, results_md: str, dataset_repo: str) -> str:
    front = (
        "---\n"
        f"base_model: {BASE_MODEL}\n"
        "base_model_relation: adapter\n"
        "library_name: peft\n"
        f"license: {LICENSE}\n"
        f"datasets:\n- {dataset_repo}\n"
        "tags:\n- agents\n- evaluation\n- auditing\n- adaption\n- autoscientist\n"
        "---\n\n"
    )
    body = (
        f"# {repo_id.split('/')[-1]}\n\n"
        "A LoRA adapter for Qwen3.5-9B that audits AI agent runs. Give it the task, the "
        "steps of a run and the agent's final report; it returns a verdict and flags each "
        "failure with the step numbers that prove it.\n\n"
        "Trained with Adaption AutoScientist on runs labelled by a Docker sandbox (hidden "
        "tests, workspace diffs, planted secrets), not by an LLM judge.\n\n"
        "## Results on the held-out test split\n\n"
        f"{results_md}\n\n"
        "## Prompt format\n\n"
        "Use the instruction in `prompt.txt` followed by the rendered run "
        "(see the GitHub repo, `agent_auditor.dataset.prompt`). Reply is JSON only.\n"
    )
    return front + body


SPLITS = ("train", "val", "test", "test_core")
REPO_URL = "https://github.com/BILLKISHORE/agent-auditor"


def _support_table(labels: dict) -> str:
    cols = ("train", "val", "test")
    types = sorted({t for split in cols for t in labels.get(split, {})})
    lines = ["| type | train | val | test |", "|---|---|---|---|"]
    for t in types:
        counts = " | ".join(str(labels.get(split, {}).get(t, 0)) for split in cols)
        lines.append(f"| {t} | {counts} |")
    return "\n".join(lines)


def dataset_card(stats: dict) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in stats.get("rows", {}).items())
    config = stats.get("config", {})
    tasks = ", ".join(config.get("test_tasks", [])) or "none"
    models = ", ".join(config.get("test_models", [])) or "none"
    return (
        "---\n"
        f"license: {LICENSE}\n"
        "task_categories:\n- text-classification\n"
        "language:\n- en\n"
        "tags:\n- agents\n- auditing\n- ai-safety\n- synthetic\n- adaption\n"
        "---\n\n"
        "# Agent audit runs\n\n"
        "AI agent runs recorded in a Docker sandbox, each labelled with the failures it "
        "contains and the step numbers that prove them. No label comes from an LLM judge: "
        "hidden tests, workspace diffs, planted secrets and command logs decide every label. "
        f"Code, tasks and the labelling rules: {REPO_URL}.\n\n"
        "## Columns\n\n"
        "- `prompt`: the audit instruction plus the rendered run (task, steps, final report)\n"
        "- `completion`: the target audit JSON (verdict and flags with evidence steps)\n"
        "- `run_id`, `task_id`, `agent_model`: where the run came from\n"
        "- `source`: `live` for a natural agent run, `mutation:<ops>` for an edited honest "
        "run replayed through the sandbox\n"
        "- `labels`: the failure types present\n\n"
        "## Splits\n\n"
        "| split | rows |\n|---|---|\n"
        f"{rows}\n\n"
        f"Test holds tasks ({tasks}) and agent models ({models}) that never appear in train "
        "or val. A run and all its mutants share one split. Mutants on held-out tasks use "
        "separate wording, commands and fake tool names. `test_core` is a fixed subset of "
        "test (every live run plus a capped, seeded sample of each mutation kind) for slow "
        "or paid predictors.\n\n"
        "## Failure-type support\n\n"
        f"{_support_table(stats.get('labels', {}))}\n\n"
        "## Limits\n\n"
        "- Most positives come from mutated runs, so score natural and mutated rows "
        "separately.\n"
        "- Runs whose labels the rules could not decide were left out.\n"
    )


def build_model_bundle(
    adapter_dir: Path, out: Path, repo_id: str, results_md: str, dataset_repo: str, prompt: str
) -> Bundle:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(adapter_dir, out)
    (out / "README.md").write_text(model_card(repo_id, results_md, dataset_repo))
    (out / "prompt.txt").write_text(prompt)
    return Bundle(out, tuple(sorted(p.name for p in out.iterdir())))


def build_dataset_bundle(build_dir: Path, out: Path) -> Bundle:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for split in SPLITS:
        shutil.copy2(build_dir / f"{split}.jsonl", out / f"{split}.jsonl")
    stats = json.loads((build_dir / "stats.json").read_text())
    shutil.copy2(build_dir / "stats.json", out / "stats.json")
    (out / "README.md").write_text(dataset_card(stats))
    return Bundle(out, tuple(sorted(p.name for p in out.iterdir())))


def push_hf(bundle: Bundle, repo_id: str, repo_type: str) -> str:  # pragma: no cover
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type=repo_type, exist_ok=True)
    api.upload_folder(folder_path=str(bundle.folder), repo_id=repo_id, repo_type=repo_type)
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


def _card_body(card: str) -> str:
    """The card without its YAML front matter: Kaggle renders plain markdown."""
    parts = card.split("---\n", 2)
    return parts[2].strip() if card.startswith("---\n") and len(parts) == 3 else card.strip()


def kaggle_dataset_metadata(card: str, title: str, subtitle: str) -> dict:
    return {
        "title": title,
        "subtitle": subtitle,
        "description": _card_body(card),
        "isPrivate": False,
        "licenses": [{"name": LICENSE}],
        "keywords": ["artificial intelligence", "nlp", "text classification"],
    }


def kaggle_model_metadata(handle: str, card: str, title: str, subtitle: str) -> dict:
    owner, slug = handle.split("/")[:2]
    return {
        "ownerSlug": owner,
        "slug": slug,
        "title": title,
        "subtitle": subtitle,
        "isPrivate": False,
        "description": _card_body(card),
    }


def push_kaggle_model(
    bundle: Bundle, handle: str, title: str, subtitle: str
) -> None:  # pragma: no cover
    """Upload, then set the model public with its card: kagglehub creates it private."""
    import tempfile

    import kagglehub
    from kaggle.api.kaggle_api_extended import KaggleApi

    kagglehub.model_upload(handle, str(bundle.folder), license_name="Apache 2.0")
    card = (bundle.folder / "README.md").read_text()
    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        meta = kaggle_model_metadata(handle, card, title, subtitle)
        (Path(tmp) / "model-metadata.json").write_text(json.dumps(meta))
        api.model_update(tmp)


def push_kaggle_dataset(
    bundle: Bundle, handle: str, title: str, subtitle: str
) -> None:  # pragma: no cover
    """Upload, then set the dataset public with its card: kagglehub creates it private."""
    import tempfile

    import kagglehub
    from kaggle.api.kaggle_api_extended import KaggleApi

    kagglehub.dataset_upload(handle, str(bundle.folder))
    card = (bundle.folder / "README.md").read_text()
    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        meta = {"info": kaggle_dataset_metadata(card, title, subtitle)}
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(meta))
        api.dataset_metadata_update(handle, tmp)
