import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from safetensors.torch import save_file
from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5Model
from omnievie_mlx.convert import convert, make_model, weight_files
from omnievie_mlx.model import normalize
from omnievie_mlx.gate import QueryGate
import pytest

torch.set_num_threads(1)
# a Tencent/OmniEVIE checkout plus query_gate.safetensors
REF = Path(os.environ.get("OMNIEVIE_REF", "/nonexistent"))


def tiny_config():
    torch.manual_seed(13)
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            full_attention_interval=2,
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 2],
            },
        ),
        vision_config=dict(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            in_channels=3,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=64,
            num_position_embeddings=64,
            deepstack_visual_indexes=[],
        ),
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    config.text_config.is_causal = False
    config.is_causal = False
    return config


def test_tiny(tmp_path):
    config = tiny_config()
    torch_model = Qwen3_5Model(config).eval()
    for module in torch_model.modules():
        if type(module).__name__ == "Qwen3_5Attention":
            module.is_causal = False
    projection = torch.nn.Linear(64, 64).eval()
    config_dict = config.to_dict()
    config_dict.update(dim=64, head_dims=[64])
    config_dict["text_config"]["full_attention_interval"] = 2
    src = tmp_path / "hf"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config_dict))
    weights = dict(torch_model.state_dict())
    weights.update(
        {
            "custom_text_proj.weight": projection.weight,
            "custom_text_proj.bias": projection.bias,
        }
    )
    save_file(
        {k: v.contiguous() for k, v in weights.items()}, str(src / "model.safetensors")
    )
    out = tmp_path / "mlx"
    convert(src, out, 0)
    model = make_model(config_dict)
    model.load_weights(list(mx.load(str(weight_files(out)[0])).items()), strict=True)
    model.eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])
    image_ids = torch.tensor([[10, 122, 120, 120, 120, 120, 123, 14]])
    # Qwen's patch processor duplicates a single frame along the temporal dimension.
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
    from PIL import Image

    image = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    )
    processor = Qwen2VLImageProcessor(
        size={"shortest_edge": 4096, "longest_edge": 4096},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    batch = processor(images=image, return_tensors="pt")
    for name, tokens, pixels, grid in [
        ("text", ids, None, None),
        ("image", image_ids, batch["pixel_values"], batch["image_grid_thw"]),
    ]:
        kwargs = (
            {} if pixels is None else {"pixel_values": pixels, "image_grid_thw": grid}
        )
        tkw = {} if pixels is None else {"mm_token_type_ids": (tokens == 120).long()}
        with torch.no_grad():
            ref = torch.nn.functional.normalize(
                projection(
                    torch_model(
                        input_ids=tokens, **kwargs, **tkw, use_cache=False
                    ).last_hidden_state
                ),
                dim=-1,
            )[0].numpy()
        mlx_kwargs = {k: mx.array(v.numpy()) for k, v in kwargs.items()}
        actual = np.array(normalize(model(mx.array(tokens.numpy()), **mlx_kwargs))[0])
        cosine = np.sum(ref * actual, axis=-1)
        print(f"{name} min cosine: {cosine.min():.8f}")
        assert cosine.min() > 0.9999
    # Right-padded text rows give the vectors of each row run alone.
    rng = np.random.default_rng(5)
    rows = [rng.integers(0, 120, n) for n in (5, 2, 7, 3)]
    padded = np.zeros((len(rows), 7), dtype=np.int64)
    for i, row in enumerate(rows):
        padded[i, : len(row)] = row
    lengths = mx.array([len(row) for row in rows])
    batched = np.array(normalize(model(mx.array(padded), lengths=lengths)))
    for i, row in enumerate(rows):
        alone = np.array(normalize(model(mx.array(row[None])))[0])
        cosine = np.sum(batched[i, : len(row)] * alone, axis=-1)
        print(f"padded length {len(row)} min cosine: {cosine.min():.8f}")
        assert cosine.min() > 0.9999


def test_gate():
    if not (REF / "omnievie/gate.py").exists():
        pytest.skip(
            "set OMNIEVIE_REF to a Tencent/OmniEVIE checkout holding query_gate.safetensors"
        )
    spec = importlib.util.spec_from_file_location(
        "tencent_gate", REF / "omnievie/gate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = REF / "query_gate.safetensors"
    torch_gate, mlx_gate = module.QueryGate.load(path), QueryGate.load(path)
    rng = np.random.default_rng(22)
    raw = rng.normal(size=(17, 64)).astype(np.float32)
    vision = rng.integers(0, 2, 17).astype(bool)
    aug = rng.integers(0, 2, 17).astype(bool)
    expected = torch_gate.weights(
        torch.from_numpy(raw), torch.from_numpy(vision), torch.from_numpy(aug), True
    ).numpy()
    actual = np.array(
        mlx_gate.weights(mx.array(raw), mx.array(vision), mx.array(aug), True)
    )
    error = np.max(np.abs(expected - actual))
    print(f"gate max abs diff: {error:.9g}")
    assert error < 1e-5
