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


def dataset_card(stats: dict) -> str:
    rows = ", ".join(f"{k}: {v}" for k, v in stats.get("rows", {}).items())
    return (
        "---\n"
        f"license: {LICENSE}\n"
        "task_categories:\n- text-classification\n"
        "tags:\n- agents\n- auditing\n- synthetic\n- adaption\n"
        "---\n\n"
        "# Agent audit runs\n\n"
        "Agent runs in a sandbox, each with environment-derived failure labels and step "
        "evidence. Columns: `prompt` (instruction plus rendered run), `completion` (target "
        "audit JSON), plus `run_id`, `task_id`, `agent_model`, `source` and `labels`.\n\n"
        f"Rows per split: {rows}.\n"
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
    for split in ("train", "val", "test"):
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


def push_kaggle_model(bundle: Bundle, handle: str) -> None:  # pragma: no cover
    import kagglehub

    kagglehub.model_upload(handle, str(bundle.folder), license_name="Apache 2.0")


def push_kaggle_dataset(bundle: Bundle, handle: str) -> None:  # pragma: no cover
    import kagglehub

    kagglehub.dataset_upload(handle, str(bundle.folder))
