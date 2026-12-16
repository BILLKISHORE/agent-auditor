import pytest

np = pytest.importorskip("numpy")

from agent_auditor.local.convert import (  # noqa: E402
    check_layers_cover_tail,
    convert_tensors,
    mlx_layer_prefix,
    peft_scale,
)


def test_converted_delta_equals_peft_delta():
    rng = np.random.default_rng(0)
    r, d_in, d_out = 4, 6, 5
    A, B = rng.normal(size=(r, d_in)), rng.normal(size=(d_out, r))
    peft = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
    }
    config = {"r": r, "lora_alpha": 8}
    out = convert_tensors(peft, config, "language_model.model.")
    a = out.tensors["language_model.model.layers.0.self_attn.q_proj.lora_a"]
    b = out.tensors["language_model.model.layers.0.self_attn.q_proj.lora_b"]
    scale = out.config["lora_parameters"]["scale"]
    np.testing.assert_allclose(scale * b.T @ a.T, (8 / r) * B @ A, rtol=1e-6)
    assert out.keys == ("self_attn.q_proj",) and out.config["num_layers"] == 1


def test_rslora_scale_uses_sqrt_rank():
    assert peft_scale({"r": 16, "lora_alpha": 32, "use_rslora": True}) == 8.0
    assert peft_scale({"r": 16, "lora_alpha": 32}) == 2.0


def test_unknown_tensor_names_are_rejected():
    with pytest.raises(ValueError, match="unexpected adapter tensor"):
        convert_tensors({"lm_head.weight": np.zeros((2, 2))}, {"r": 2}, "")


def test_prefix_and_tail_checks():
    assert mlx_layer_prefix(["x.embed", "language_model.model.layers.0.mlp.up_proj.weight"]) == (
        "language_model.model."
    )
    check_layers_cover_tail((2, 3), 4)
    with pytest.raises(ValueError):
        check_layers_cover_tail((0, 1), 4)
