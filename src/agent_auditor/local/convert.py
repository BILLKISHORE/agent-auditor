"""Convert a PEFT LoRA adapter (what Adaption AutoScientist exports) into mlx-lm's adapter
format, so it runs on a quantized MLX base without merging full-precision weights.

PEFT:   delta_W = (alpha / r) * B @ A          A: (r, in), B: (out, r)
mlx-lm: delta_W = scale * lora_b.T @ lora_a.T  lora_a: (in, r), lora_b: (r, out)
So lora_a = A.T, lora_b = B.T and scale = alpha / r (alpha / sqrt(r) with rsLoRA).
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PEFT_KEY = re.compile(
    r"^(?:base_model\.model\.)?(?P<prefix>.*?)layers\.(?P<layer>\d+)\.(?P<rest>.+)\.lora_(?P<ab>[AB])\.weight$"
)


@dataclass(frozen=True)
class ConvertedAdapter:
    tensors: dict[str, np.ndarray]
    config: dict
    keys: tuple[str, ...]
    layers: tuple[int, ...]


def peft_scale(peft_config: dict) -> float:
    r = float(peft_config["r"])
    alpha = float(peft_config.get("lora_alpha", r))
    return alpha / math.sqrt(r) if peft_config.get("use_rslora") else alpha / r


def convert_tensors(
    peft_tensors: dict[str, np.ndarray], peft_config: dict, mlx_prefix: str
) -> ConvertedAdapter:
    """mlx_prefix: the MLX model's parameter path up to `layers.`, e.g.
    `language_model.model.` (found from the loaded model by `mlx_layer_prefix`)."""
    out: dict[str, np.ndarray] = {}
    keys, layers = set(), set()
    for name, tensor in peft_tensors.items():
        match = _PEFT_KEY.match(name)
        if match is None:
            raise ValueError(f"unexpected adapter tensor name: {name}")
        rest, layer, ab = match["rest"], int(match["layer"]), match["ab"]
        keys.add(rest)
        layers.add(layer)
        leaf = "lora_a" if ab == "A" else "lora_b"
        out[f"{mlx_prefix}layers.{layer}.{rest}.{leaf}"] = tensor.T
    config = {
        "fine_tune_type": "lora",
        "num_layers": len(layers),
        "lora_parameters": {
            "rank": int(peft_config["r"]),
            "scale": peft_scale(peft_config),
            "dropout": 0.0,
            "keys": sorted(keys),
        },
    }
    return ConvertedAdapter(out, config, tuple(sorted(keys)), tuple(sorted(layers)))


def mlx_layer_prefix(parameter_names: list[str]) -> str:
    for name in parameter_names:
        idx = name.find("layers.0.")
        if idx != -1:
            return name[:idx]
    raise ValueError("model has no `layers.0.` parameters")


def check_layers_cover_tail(layers: tuple[int, ...], total_layers: int) -> None:
    """mlx-lm applies LoRA to the last `num_layers` blocks, so the adapted layers must be
    exactly that tail (AutoScientist adapts all of them)."""
    expected = tuple(range(total_layers - len(layers), total_layers))
    if layers != expected:
        raise ValueError(f"adapter layers {layers[:3]}... are not the last {len(layers)} blocks")


def write_mlx_adapter(converted: ConvertedAdapter, out_dir: Path) -> None:
    """Uses MLX for IO: it reads and writes bf16, which safetensors.numpy cannot."""
    import mlx.core as mx

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: mx.array(v) if isinstance(v, np.ndarray) else v for k, v in converted.tensors.items()
    }
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), arrays)
    (out_dir / "adapter_config.json").write_text(json.dumps(converted.config, indent=1))


def load_peft(adapter_dir: Path) -> tuple[dict, dict]:
    import mlx.core as mx

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    return mx.load(str(adapter_dir / "adapter_model.safetensors")), config


def verify_applied(model: object, converted: ConvertedAdapter) -> int:
    """After mlx_lm.load(..., adapter_path=...), every converted tensor must exist as a
    model parameter: mlx-lm silently skips names it does not know, which would leave an
    adapter quietly unapplied. Returns the number of LoRA tensors found."""
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.parameters()))
    missing = [name for name in converted.tensors if name not in params]
    if missing:
        raise ValueError(f"{len(missing)} adapter tensors did not land, e.g. {missing[:3]}")
    return len(converted.tensors)
