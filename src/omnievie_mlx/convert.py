"""Convert a local Hugging Face OmniEVIE checkpoint."""

import argparse
import json
import shutil
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.models.qwen3_5 import ModelConfig
from .model import Model


def weight_files(path):
    index = path / "model.safetensors.index.json"
    if index.exists():
        return [
            path / p
            for p in sorted(set(json.loads(index.read_text())["weight_map"].values()))
        ]
    return sorted(path.glob("model*.safetensors"))


def resolve(path):
    """A local directory, or a Hugging Face repo id downloaded to the local cache."""
    if Path(path).exists():
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(path)))


def make_model(config):
    return Model(
        ModelConfig.from_dict(config),
        config.get("dim", max(config.get("head_dims", [2048]))),
    )


def quantize_model(model, bits, group, embed=False, weights=None):
    if group <= 0:
        raise ValueError("quantization group size must be positive")

    def predicate(path, module):
        if path == "language_model.model.embed_tokens" and (
            embed or (weights is not None and path + ".scales" in weights)
        ):
            width = module.weight.shape[-1]
            if width % group:
                raise ValueError(
                    f"embedding width {width} is not divisible by group size {group}"
                )
        if weights is not None:
            return (
                (
                    {"bits": 8, "group_size": group}
                    if path == "language_model.model.embed_tokens"
                    else True
                )
                if path + ".scales" in weights
                else False
            )
        if path == "language_model.model.embed_tokens":
            return {"bits": 8, "group_size": group} if embed else False
        return (
            bits != 0
            and path.startswith("language_model.model.layers.")
            and isinstance(module, nn.Linear)
            and module.weight.shape[-1] % group == 0
        )

    nn.quantize(model, group_size=group, bits=bits or 8, class_predicate=predicate)


def convert(source, out, bits=0, group=64, embed=False):
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out:
        raise ValueError("source and output directories must be different")
    config = json.loads((source / "config.json").read_text())
    model = make_model(config)
    weights = {}
    files = weight_files(source)
    if not files:
        raise FileNotFoundError("No model safetensors found")
    for f in files:
        weights.update(mx.load(str(f)))
    # The base model's sanitizer recognizes the Transformers wrapper prefixes.
    remapped = {}
    for key, value in weights.items():
        if key.startswith(("language_model.", "visual.")):
            key = "model." + key
        remapped[key] = value
    weights = model.sanitize(remapped)
    model.load_weights(list(weights.items()), strict=True)
    del remapped, weights
    if bits or embed:
        quantize_model(model, bits, group, embed)
        config["quantization"] = {
            "bits": bits or 8,
            "group_size": group,
            "mode": "affine",
        }
    else:
        config.pop("quantization", None)
    out.mkdir(parents=True, exist_ok=True)
    aux = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
        "chat_template.json",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "query_gate.safetensors",
        "LICENSE.txt",
        "NOTICE",
        "sentence_bert_config.json",
    )
    for stale in [
        *out.glob("model*.safetensors"),
        out / "model.safetensors.index.json",
        *(out / a for a in (*aux, "config.json")),
    ]:
        if stale.exists():
            stale.unlink()  # a reconversion must not leave shards or an index of an older one
    tensors = dict(tree_flatten(model.parameters()))
    # Avoid creating huge extra copies; split on tensor boundaries.
    shards, shard, size = [], {}, 0
    for name, value in tensors.items():
        nbytes = value.size * value.dtype.size
        if shard and size + nbytes > 5_000_000_000:
            shards.append(shard)
            shard, size = {}, 0
        shard[name] = value
        size += nbytes
    if shard:
        shards.append(shard)
    mapping = {}
    for i, shard in enumerate(shards):
        name = (
            "model.safetensors"
            if len(shards) == 1
            else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        )
        mx.save_safetensors(str(out / name), shard, metadata={"format": "mlx"})
        mapping.update({key: name for key in shard})
    if len(shards) > 1:
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": mapping}, indent=2)
        )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in aux:
        if (source / name).exists():
            shutil.copy2(source / name, out / name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--hf",
        required=True,
        help="local directory of the Hugging Face OmniEVIE checkpoint",
    )
    p.add_argument(
        "--out", required=True, help="output directory (must differ from --hf)"
    )
    p.add_argument(
        "--q-bits",
        type=int,
        choices=(0, 4, 8),
        default=0,
        help="bits for the text decoder projections; 0 keeps bf16 (default: 0)",
    )
    p.add_argument(
        "--q-group", type=int, default=64, help="quantization group size (default: 64)"
    )
    p.add_argument(
        "--q-embed",
        action="store_true",
        help="also store the token embedding at 8 bits",
    )
    a = p.parse_args()
    convert(a.hf, a.out, a.q_bits, a.q_group, a.q_embed)


if __name__ == "__main__":
    main()
