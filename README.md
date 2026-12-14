<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">omnievie-mlx</h1>

<p align="center"><b>OmniEVIE multi-vector retrieval on MLX</b></p>

<p align="center">
  <img alt="Text and image: supported" src="https://img.shields.io/badge/text%20and%20image-supported-41B9B9">
  <img alt="Video: with the [video] extra" src="https://img.shields.io/badge/video-%5Bvideo%5D%20extra-41B9B9">
  <img alt="Query gate: supported" src="https://img.shields.io/badge/query%20gate-supported-41B9B9">
  <img alt="Converter: 8-bit and 4-bit" src="https://img.shields.io/badge/converter-8--bit%20and%204--bit-41B9B9">
  <br>
  <img alt="mlx-vlm 0.8.1+" src="https://img.shields.io/badge/mlx--vlm-0.8.1%2B-000000?logo=apple&amp;logoColor=white">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&amp;logoColor=white">
  <img alt="transformers 5.13+" src="https://img.shields.io/badge/transformers-5.13%2B-FFD21E?logo=huggingface&amp;logoColor=black">
  <img alt="Model: OmniEVIE-4B" src="https://img.shields.io/badge/model-OmniEVIE--4B-555555">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

omnievie-mlx runs [tencent/OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B), a multi-vector retrieval model for text, images, visual documents and video, in MLX on top of [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), with the model's Matryoshka prefixes, MaxSim scoring and Tencent's optional query gate.

## Install

Requires Python >= 3.13, mlx-vlm >= 0.8.1 and transformers >= 5.13.

```sh
pip install mlx-vlm "git+https://github.com/XylolabsInc/omnievie-mlx"
# For video inputs, install the video extra instead:
pip install "omnievie-mlx[video] @ git+https://github.com/XylolabsInc/omnievie-mlx"
```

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
