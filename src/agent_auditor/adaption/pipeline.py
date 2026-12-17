"""Adaption training pipeline: upload the training split, launch AutoScientist, wait,
download the trained adapter. Every paid step is logged to tasks/credits.md by the CLI.

Only the train split is uploaded. AutoScientist holds out part of the upload for its
own win-rate evaluation; our held-out tasks and agent model never leave the machine
until release, so our test numbers stay clean.
"""

import json
import logging
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}
# A raw upload stores its columns as original_* (and leaves enhanced_* empty), so a
# training launch must name the stored columns, not the upload's.
TRAIN_COLUMN_MAPPING = {"prompt": "original_prompt", "completion": "original_completion"}


@dataclass(frozen=True)
class TrainingRun:
    dataset_id: str
    experiment_id: str
    model: str


def export_for_upload(split_file: Path, out_file: Path) -> int:
    """Keep only the prompt and completion columns, so no labels or metadata leak
    into the platform's evaluation holdout beyond what the completion carries."""
    count = 0
    with split_file.open() as src, out_file.open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            dst.write(json.dumps({"prompt": row["prompt"], "completion": row["completion"]}) + "\n")
            count += 1
    return count


def upload_dataset(client: Any, jsonl: Path) -> str:
    dataset = client.datasets.upload_file(
        str(jsonl), processing_mode="raw", column_mapping=COLUMN_MAPPING
    )
    dataset_id = dataset.dataset_id
    client.datasets.wait_for_completion(dataset_id)
    log.info("uploaded %s as dataset %s", jsonl.name, dataset_id)
    return dataset_id


def recommend(client: Any, dataset_id: str, model: str) -> dict:
    response = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=model)
    return response.to_dict()


def pinned_hyperparams(client: Any, experiment_id: str) -> dict:
    """The winning settings of an earlier run, so a retrain changes only the data."""
    best = client.autoscientist.get(experiment_id).to_dict().get("best_hyperparams") or {}
    return {k: v for k, v in best.items() if v is not None}


def launch(
    client: Any,
    dataset_id: str,
    model: str,
    max_iterations: int | None = None,
    hyperparams: dict | None = None,
) -> TrainingRun:
    kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "model": model,
        "training_method": "instruction",
        "data_format": "chat",
        "column_mapping": TRAIN_COLUMN_MAPPING,
        # every training row comes from the sandbox; no platform-synthesized rows
        "augmentation_domain_rows": 0,
        "augmentation_general_rows": 0,
        "idempotency_key": f"agent-auditor-{dataset_id}-{model}",
    }
    if max_iterations is not None:
        kwargs["max_iterations"] = max_iterations
    if hyperparams:
        kwargs["hyperparams"] = hyperparams
    run = client.autoscientist.create(**kwargs)
    log.info("launched AutoScientist %s on %s", run.id, model)
    return TrainingRun(dataset_id=dataset_id, experiment_id=run.id, model=model)


def wait(client: Any, experiment_id: str) -> dict:
    return client.autoscientist.wait_for_completion(experiment_id).to_dict()


def download(client: Any, experiment_id: str, dest: Path) -> Path:
    """Download and safely extract the best iteration's adapter."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"{experiment_id}.tar"
    response = client.autoscientist.download(experiment_id)
    response.write_to_file(str(archive))
    out = dest / experiment_id
    with _open_archive(archive) as tar:
        tar.extractall(out, filter="data")  # rejects absolute paths, links out, devices
    return out


def _open_archive(archive: Path) -> tarfile.TarFile:
    """Adapters arrive zstd-compressed, which tarfile only reads natively from 3.14."""
    with archive.open("rb") as handle:
        is_zstd = handle.read(4) == ZSTD_MAGIC
    if not is_zstd:
        return tarfile.open(archive)
    import zstandard

    plain = archive.with_suffix(".plain.tar")
    with archive.open("rb") as src, plain.open("wb") as dst:
        zstandard.ZstdDecompressor().copy_stream(src, dst)
    return tarfile.open(plain)
