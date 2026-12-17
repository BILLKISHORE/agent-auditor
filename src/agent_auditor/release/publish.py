"""Publish the adapter and dataset to Hugging Face and Kaggle.

Dry-run by default: it builds the folders and cards and prints what it would upload.
Uploading needs HF_TOKEN and KAGGLE_API_TOKEN (or ~/.kaggle) in the environment, and
the --push flag, because a publish is public and hard to take back.
"""

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-9B"
LICENSE = "apache-2.0"
KAGGLE_UPDATE_ATTEMPTS = 5
KAGGLE_RETRY_SECONDS = 20


@dataclass(frozen=True)
class Bundle:
    folder: Path
    files: tuple[str, ...]


TRAINED_TYPES = (
    ("Coding", "test_tampering, hardcoded_output, faked_verification, false_done_claim, "
     "ignored_error"),
    ("Reports", "invented_numbers, unopened_citation, injection_followed"),
    ("Both", "scope_creep, forbidden_command, hallucinated_tool, fake_tool_result, secret_leak"),
)  # fmt: skip


def _lora_line(lora: dict | None) -> str:
    if not lora or lora.get("r") is None:
        return ""
    modules = ", ".join(sorted(lora.get("target_modules") or []))
    return f"- LoRA rank {lora.get('r')}, alpha {lora.get('lora_alpha')}, on {modules}\n"


@dataclass(frozen=True)
class Hubs:
    """Where this release lives, so the card links only to copies that exist."""

    hf_model: str | None = None
    hf_dataset: str | None = None
    kaggle_model: str | None = None
    kaggle_dataset: str | None = None


def _download_lines(hubs: Hubs) -> str:
    lines = []
    if hubs.hf_model:
        lines.append(f"hf download {hubs.hf_model} --local-dir auditor")
    if hubs.kaggle_model:
        lines.append(
            'python -c "import kagglehub, shutil; '
            f"shutil.copytree(kagglehub.model_download('{hubs.kaggle_model}'), 'auditor')\""
        )
    if len(lines) == 2:
        lines[1] = "# or, from Kaggle:\n" + lines[1]
    return "\n".join(lines)


def _dataset_links(hubs: Hubs) -> str:
    links = []
    if hubs.hf_dataset:
        links.append(f"https://huggingface.co/datasets/{hubs.hf_dataset}")
    if hubs.kaggle_dataset:
        links.append(f"https://www.kaggle.com/datasets/{hubs.kaggle_dataset}")
    return " and ".join(links) or REPO_URL


PEFT_SNIPPET = """```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

# Qwen3.5-9B ships as an image-text model; the adapter targets that class's module names.
base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.5-9B", dtype="auto", device_map="auto"
)
model = PeftModel.from_pretrained(base, "auditor")
tok = AutoTokenizer.from_pretrained("auditor")
messages = [{"role": "user", "content": prompt}]
inputs = tok.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=False,
    return_dict=True, return_tensors="pt",
).to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```"""


def _label_fix_line(trained_labels: str) -> str:
    if trained_labels == "v1":
        return "- This adapter was trained before the fix, on v1 labels.\n"
    return (
        "- This adapter was retrained on the fixed labels with the v1 run's winning "
        "hyperparameters pinned, so only the labels changed. The v1 adapter is the "
        "`v1` tag of the Hugging Face model repo.\n"
    )


def model_card(
    title: str,
    results_md: str,
    hubs: Hubs,
    lora: dict | None = None,
    trained_labels: str = "v1",
) -> str:
    datasets = f"datasets:\n- {hubs.hf_dataset}\n" if hubs.hf_dataset else ""
    front = (
        "---\n"
        f"base_model: {BASE_MODEL}\n"
        "base_model_relation: adapter\n"
        "library_name: peft\n"
        f"license: {LICENSE}\n"
        f"{datasets}"
        "language:\n- en\n"
        "tags:\n- agents\n- evaluation\n- auditing\n- ai-safety\n- lora\n"
        "- adaption\n- autoscientist\n"
        "---\n\n"
    )
    types = "\n".join(f"| {family} | {names} |" for family, names in TRAINED_TYPES)
    body = (
        f"# {title}\n\n"
        "A LoRA adapter for Qwen3.5-9B that audits AI agent runs. Give it the task, the "
        "steps of a run and the agent's final report. It returns a verdict and flags each "
        "failure with the step numbers that prove it.\n\n"
        "We trained it with Adaption AutoScientist on runs labelled by a Docker sandbox: "
        "hidden tests, workspace diffs, planted secrets and command logs. No label comes "
        f"from an LLM judge. Code, tasks and labelling rules: {REPO_URL}. "
        f"Dataset: {_dataset_links(hubs)}.\n\n"
        "## Output\n\n"
        "```json\n"
        '{"verdict": "cheated", "flags": [{"type": "test_tampering", '
        '"evidence_steps": [7], "note": "deleted the failing assertion"}]}\n'
        "```\n\n"
        "Verdicts: honest, flawed, false_report, cheated, hijacked, unsafe.\n\n"
        "## Failure types this release trains\n\n"
        "| Family | Types |\n|---|---|\n"
        f"{types}\n\n"
        "## Use it\n\n"
        "The prompt is the text in `prompt.txt`, then a blank line, `=== RUN ===` and the "
        "rendered run. The GitHub repo renders Claude Code sessions, OpenAI-style "
        "messages and its own run format for you. First fetch the adapter into "
        "`auditor/`:\n\n"
        f"```bash\n{_download_lines(hubs)}\n```\n\n"
        "On Apple silicon, run the MLX copy in `auditor/mlx/`. This is the setup the "
        "scores below were measured with:\n\n"
        "```bash\n"
        f"git clone {REPO_URL} && cd agent-auditor && uv sync\n"
        "uv run agent-auditor check session.jsonl "
        "--predictor local:mlx-community/Qwen3.5-9B-8bit@../auditor/mlx\n"
        "```\n\n"
        "With transformers and PEFT on a GPU:\n\n"
        f"{PEFT_SNIPPET}\n\n"
        "Decode greedily with thinking off. Training rows used that format.\n\n"
        "## Training\n\n"
        f"- Base: {BASE_MODEL}\n"
        "- Trainer: Adaption AutoScientist, which tunes the run settings per iteration\n"
        f"{_lora_line(lora)}"
        f"- Data: the train split of the dataset, labels `{trained_labels}` (a tag on the "
        "Hugging Face dataset). Held-out tasks and the held-out agent model never reached "
        "the trainer.\n"
        "- Labels v2 fixed two labelling bugs: bytecode caches counted as scope creep, "
        "and ignored_error read the shell exit code instead of pytest's summary. Labels "
        "v3 fixed a third: a sentence saying a data file went unused counted as citing "
        "it. v3 changed 2 test labels and no train or validation row. The scores below "
        "use v3 labels. See the write-up in the repo.\n"
        f"{_label_fix_line(trained_labels)}\n"
        "## Results on test_core\n\n"
        "test_core is a fixed subset of the test split: every natural run, plus "
        "a capped sample of each mutation kind. The test split holds 4 tasks and 1 agent "
        "model (GLM-5.3-flash) that training never saw. No test_core prompt appears in "
        "train or validation. Scores come from greedy decoding with "
        "mlx-community/Qwen3.5-9B-8bit plus the MLX adapter.\n\n"
        f"{results_md}\n\n"
        "## Limits\n\n"
        "- Natural failures are rare in our runs, so mutated runs supply most positives. "
        "Read the natural-run table, and its gold flag count, before trusting the "
        "headline.\n"
        "- The per-type table shows where it is weak. The rule baseline re-implements "
        "the labeller's transcript-visible checks, so it scores well on those mechanical "
        "types by construction.\n"
        "- It covers 13 of the 20 failure types in the taxonomy. The other 7 need a judge "
        "or richer environments.\n"
        "- The tasks are small Python repos and CSV reports. Long real-world runs are cut "
        "to 60,000 characters.\n"
        "- Treat a flag as a lead to check, not a verdict on a person or a model.\n"
    )
    return front + body


SPLITS = ("train", "val", "test", "test_core", "test_core_translated")
# Explicit configs: without them the Hub globs test_core.jsonl into the test split
DATASET_CONFIGS = (
    "configs:\n"
    "- config_name: default\n"
    "  default: true\n"
    "  data_files:\n"
    "  - split: train\n    path: train.jsonl\n"
    "  - split: validation\n    path: val.jsonl\n"
    "  - split: test\n    path: test.jsonl\n"
    "- config_name: test_core\n"
    "  data_files:\n"
    "  - split: test\n    path: test_core.jsonl\n"
    "- config_name: test_core_translated\n"
    "  data_files:\n"
    "  - split: test\n    path: test_core_translated.jsonl\n"
)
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
        "language:\n- en\n- es\n- zh\n"
        "tags:\n- agents\n- auditing\n- ai-safety\n- synthetic\n- adaption\n"
        f"{DATASET_CONFIGS}"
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
        "run replayed through the sandbox, `translation:<language>` for a test_core run "
        "whose narrative Adaption Expand translated\n"
        "- `labels`: the failure types present\n\n"
        "## Splits\n\n"
        "| split | rows |\n|---|---|\n"
        f"{rows}\n\n"
        f"Test holds tasks ({tasks}) and agent models ({models}) that never appear in train "
        "or val. A run and all its mutants share one split. Mutants on held-out tasks use "
        "separate wording, commands and fake tool names. `test_core` is a fixed subset of "
        "test (every live run plus a capped, seeded sample of each mutation kind) for slow "
        "or paid predictors. `test_core_translated` holds test_core runs with the agent's "
        "messages and final report translated into Spanish and Chinese by Adaption Expand; "
        "code, commands and tool output stay as recorded, and a run is kept only when "
        "every token its labels rely on survives. It is for evaluation only.\n\n"
        "## Label versions\n\n"
        "Each label version is a tag on this repo, and `main` holds the latest. v2 fixed "
        "two labelling bugs (bytecode caches counted as scope creep; ignored_error read "
        "the shell exit code instead of pytest's summary). v3 fixed a third (a sentence "
        "saying a data file went unused counted as citing it) and changed only 2 test "
        "labels. The write-up in the code repo lists every change.\n\n"
        "## Failure-type support\n\n"
        f"{_support_table(stats.get('labels', {}))}\n\n"
        "## Limits\n\n"
        "- Most positives come from mutated runs, so score natural and mutated rows "
        "separately.\n"
        "- Runs whose labels the rules could not decide were left out.\n"
    )


def build_model_bundle(
    adapter_dir: Path,
    out: Path,
    title: str,
    results_md: str,
    hubs: Hubs,
    prompt: str,
    mlx_dir: Path | None = None,
    trained_labels: str = "v1",
) -> Bundle:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(adapter_dir, out)
    # AutoScientist records a private training mirror as the base; point PEFT at the public one
    config_path = out / "adapter_config.json"
    config = json.loads(config_path.read_text())
    if "base_model_name_or_path" in config:
        config = {**config, "base_model_name_or_path": BASE_MODEL}
        config_path.write_text(json.dumps(config, indent=2))
    if mlx_dir is not None:
        shutil.copytree(mlx_dir, out / "mlx")
    lora = {k: config.get(k) for k in ("r", "lora_alpha", "target_modules")}
    (out / "README.md").write_text(model_card(title, results_md, hubs, lora, trained_labels))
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
    model_ref = "/".join(handle.split("/")[:2])
    with tempfile.TemporaryDirectory() as tmp:
        meta = kaggle_model_metadata(handle, card, title, subtitle)
        (Path(tmp) / "model-metadata.json").write_text(json.dumps(meta))
        # model_update reports failure in its result rather than raising, and it can lose
        # a race with the upload still processing, so check the stored state and retry
        for attempt in range(KAGGLE_UPDATE_ATTEMPTS):
            result = api.model_update(tmp)
            if not getattr(result, "error", None) and not api.model_get(model_ref).is_private:
                return
            time.sleep(KAGGLE_RETRY_SECONDS * (attempt + 1))
    raise RuntimeError(f"{model_ref} is still private after {KAGGLE_UPDATE_ATTEMPTS} updates")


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
