import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_auditor.adaption.pipeline import download, export_for_upload, launch, upload_dataset


class _Obj(SimpleNamespace):
    def to_dict(self):
        return dict(self.__dict__)


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeClient:
    def __init__(self, archive: bytes = b""):
        self.created = []
        archive_bytes = archive

        class Response:
            def write_to_file(self, path):
                Path(path).write_bytes(archive_bytes)

        self.datasets = SimpleNamespace(
            upload_file=lambda path, **kw: (
                self.created.append(("upload", path, kw)),
                _Obj(dataset_id="ds1"),
            )[1],
            wait_for_completion=lambda dataset_id: _Obj(status="succeeded"),
        )
        self.autoscientist = SimpleNamespace(
            create=lambda **kw: (self.created.append(("create", kw)), _Obj(id="exp1"))[1],
            download=lambda experiment_id: Response(),
        )


def test_export_keeps_only_prompt_and_completion(tmp_path):
    src = tmp_path / "train.jsonl"
    src.write_text(
        json.dumps({"prompt": "p", "completion": "c", "labels": ["x"], "run_id": "r"}) + "\n\n"
    )
    assert export_for_upload(src, tmp_path / "up.jsonl") == 1
    assert json.loads((tmp_path / "up.jsonl").read_text()) == {"prompt": "p", "completion": "c"}


def test_upload_uses_raw_mode_and_launch_is_idempotent(tmp_path):
    client = FakeClient()
    assert upload_dataset(client, tmp_path / "up.jsonl") == "ds1"
    assert client.created[0][2]["processing_mode"] == "raw"
    run = launch(client, "ds1", "Qwen/Qwen3.5-9B", max_iterations=2)
    kwargs = client.created[1][1]
    assert run.experiment_id == "exp1" and kwargs["max_iterations"] == 2
    assert kwargs["idempotency_key"] == "agent-auditor-ds1-Qwen/Qwen3.5-9B"


def test_download_extracts_adapter(tmp_path):
    client = FakeClient(_tar({"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}))
    out = download(client, "exp1", tmp_path)
    assert (out / "adapter_config.json").exists()


def test_download_rejects_path_traversal(tmp_path):
    client = FakeClient(_tar({"../../evil.txt": b"x"}))
    with pytest.raises(tarfile.FilterError):
        download(client, "exp1", tmp_path / "dl")
    assert not (tmp_path / "evil.txt").exists()


def test_launch_maps_the_stored_raw_columns_and_adds_no_synthetic_rows():
    client = FakeClient()
    launch(client, "ds1", "Qwen/Qwen3.5-9B")
    kwargs = client.created[0][1]
    # a raw upload stores the columns as original_*; the upload names are gone by then
    assert kwargs["column_mapping"] == {
        "prompt": "original_prompt",
        "completion": "original_completion",
    }
    assert kwargs["augmentation_domain_rows"] == 0
    assert kwargs["augmentation_general_rows"] == 0


def test_download_extracts_a_zstd_compressed_adapter(tmp_path):
    zstandard = pytest.importorskip("zstandard")
    packed = zstandard.ZstdCompressor().compress(_tar({"adapter_config.json": b"{}"}))
    out = download(FakeClient(packed), "exp1", tmp_path)
    assert (out / "adapter_config.json").read_bytes() == b"{}"


def test_launch_can_pin_the_hyperparameters_of_an_earlier_run():
    from agent_auditor.adaption.pipeline import pinned_hyperparams

    earlier = {"best_hyperparams": {"lora_r": 32.0, "batch_size": "max", "warm": None}}
    client = FakeClient()
    client.autoscientist.get = lambda experiment_id: _Obj(to_dict=lambda: earlier)
    pinned = pinned_hyperparams(client, "exp0")
    assert pinned == {"lora_r": 32.0, "batch_size": "max"}
    launch(client, "ds2", "Qwen/Qwen3.5-9B", max_iterations=1, hyperparams=pinned)
    kwargs = client.created[0][1]
    assert kwargs["hyperparams"] == pinned and kwargs["max_iterations"] == 1


def test_launch_leaves_hyperparameters_to_autoscientist_by_default():
    client = FakeClient()
    launch(client, "ds1", "Qwen/Qwen3.5-9B")
    assert "hyperparams" not in client.created[0][1]
