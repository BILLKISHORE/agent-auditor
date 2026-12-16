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
        out[f"{mlx_prefix}layers.{layer}.{rest}.{leaf}"] = np.ascontiguousarray(tensor.T)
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
    from safetensors.numpy import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(converted.tensors, str(out_dir / "adapters.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(converted.config, indent=1))


def load_peft(adapter_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    from safetensors.numpy import load_file

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    return {k: v.astype(np.float32) for k, v in tensors.items()}, config
