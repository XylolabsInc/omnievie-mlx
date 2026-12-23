<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">omnievie-mlx</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/omnievie-6b0a5bfe9598849affeaf295"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="#install"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Run OmniEVIE-4B retrieval on Apple Silicon with MLX and mlx-vlm. After [installing the package](#install), encode a text query as per-token vectors.

```sh
python -c 'from omnievie_mlx import OmniEVIEMLX
model = OmniEVIEMLX.load("Xylolabs/OmniEVIE-4B-MLX-8bit")
print(model.encode_query(["a red car"])[0].shape)'
```

The 8-bit MLX export scored [80.10 nDCG@10](https://huggingface.co/Xylolabs/OmniEVIE-4B-MLX-8bit/blob/bac7c503f0d23247eedc54bed22c7996ffba556c/BENCHMARKS.md#L8) on the ViDoRe V3 CS document retrieval split.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/omnievie-6b0a5bfe9598849affeaf295) · [Xylolabs](https://xylolabs.com)

<a id="install"></a>

## Quickstart

omnievie-mlx runs Tencent's OmniEVIE-4B retrieval model on a Mac with MLX. It turns text, images and video frames into one vector per token and scores a query against documents with MaxSim.

1. Use Python 3.13 or newer; the package needs mlx-vlm 0.8.1+ and transformers 5.13+.
2. `pip install mlx-vlm "git+https://github.com/XylolabsInc/omnievie-mlx"` installs it. For video, install `"omnievie-mlx[video] @ git+https://github.com/XylolabsInc/omnievie-mlx"` instead, which adds torch and torchvision.
3. Load `Xylolabs/OmniEVIE-4B-MLX-8bit` from the Hub, or convert your own checkpoint (see [Convert](#convert)).

[Encode and score](#encode-and-score) and [Query gate](#query-gate) below show the API; [CHANGELOG.md](CHANGELOG.md) lists changes per release.

[docs/agent-quickstart.md](docs/agent-quickstart.md) has a prompt for coding agents, the host checks and the common failures.

## Encode and score

```python
import mlx.core as mx
from PIL import Image
from omnievie_mlx import OmniEVIEMLX, maxsim

model = OmniEVIEMLX.load("Xylolabs/OmniEVIE-4B-MLX-8bit")   # or a local directory
q = model.encode_query(["Which model ranks first on the MMEB leaderboard?"])[0]
docs = model.encode_document(["A text document.", Image.open("page.png")])
scores = mx.stack([maxsim(q, d) for d in docs])
mx.eval(scores)
scores = scores.tolist()
```

Queries take text, an image, `{"image": image, "text": question}` or `{"video": frames}`; documents take text, an image or `{"video": frames}`. Text-to-video queries use `prompt_name="query_video"`. `truncate_dim` (64, 128, 256, 512, 1024 or 2048) keeps a renormalized prefix of each vector. Text-only inputs can be encoded in padded batches with `batch_size=8`; the default 1 runs each input on its own.

## Query gate

```python
from omnievie_mlx import OmniEVIEMLX, QueryGate, maxsim

model = OmniEVIEMLX.load("Xylolabs/OmniEVIE-4B-MLX-8bit")
gate = QueryGate.load("Xylolabs/OmniEVIE-4B-MLX-8bit")
vec, vision, aug, has_text = model.encode_query(["a red car"], truncate_dim=64, return_masks=True)[0]
weighted = maxsim(vec, model.encode_document(["a red car in a street"], truncate_dim=64)[0],
                  gate.weights(vec, vision, aug, has_text))
```

The gate takes the vectors `encode_query` returns with `truncate_dim=64`; `gate.weights` raises `ValueError` for any other width.

## Convert

```sh
python -m omnievie_mlx.convert --hf /path/to/OmniEVIE-4B --out OmniEVIE-4B-MLX-8bit --q-bits 8 --q-embed
```

`--q-bits 8` or `4` quantizes the text decoder's linear projections (`--q-group N` sets the group size, default 64); `--q-embed` stores the token embedding at 8 bits; the vision tower, norms and projection stay bf16. `--q-bits 0` converts without quantization, except that `--q-embed` still stores the token embedding at 8 bits.

## License

Apache-2.0 for this package (`LICENSE`). `gate.py` ports Tencent's OmniEVIE query gate, Copyright (C) 2026 Tencent, under the Apache License 2.0 (`LICENSE-APACHE-2.0`, `NOTICE`). Weights converted from `tencent/OmniEVIE-4B` keep Tencent's Apache-2.0 license.
