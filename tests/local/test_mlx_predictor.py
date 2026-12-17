from agent_auditor.local.mlx_predictor import from_spec


def test_spec_parses_model_and_optional_adapter():
    base = from_spec("local:mlx-community/Qwen3.5-9B-8bit")
    assert base.adapter_path is None and base.name == "local-Qwen3.5-9B-8bit"
    tuned = from_spec("local:models/base@models/adapter-mlx")
    assert tuned.adapter_path == "models/adapter-mlx" and tuned.name.endswith("+adapter")


def test_each_adapter_dir_gets_its_own_predictor_name_so_caches_never_mix():
    from agent_auditor.local.mlx_predictor import from_spec

    v1 = from_spec("local:models/qwen3.5-9b-8bit@models/adapter-mlx")
    v2 = from_spec("local:models/qwen3.5-9b-8bit@models/adapter-mlx-v2")
    assert v1.name == "local-qwen3.5-9b-8bit+adapter"  # first adapter keeps its report names
    assert v2.name == "local-qwen3.5-9b-8bit+adapter-mlx-v2"
