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

Search text, images and video on Apple Silicon with the OmniEVIE-4B retrieval model, MLX and mlx-vlm. After [installing the package](#install), encode a text query as per-token vectors.

```sh
python -c 'from omnievie_mlx import OmniEVIEMLX
model = OmniEVIEMLX.load("Xylolabs/OmniEVIE-4B-MLX-8bit")
print(model.encode_query(["a red car"])[0].shape)'
```

The 8-bit MLX export scored [80.10 nDCG@10](https://huggingface.co/Xylolabs/OmniEVIE-4B-MLX-8bit/blob/bac7c503f0d23247eedc54bed22c7996ffba556c/BENCHMARKS.md#L8) on the ViDoRe V3 CS document retrieval split.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/omnievie-6b0a5bfe9598849affeaf295) · [Xylolabs](https://xylolabs.com)

<a id="install"></a>

## Quickstart for humans

You need a Mac with Apple Silicon, macOS 15 or newer, git (`xcode-select --install`) and about 10 GB of free disk space. Install [uv](https://docs.astral.sh/uv/) and the package:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.13 && . .venv/bin/activate
uv pip install mlx-vlm "omnievie-mlx[video] @ git+https://github.com/XylolabsInc/omnievie-mlx@v0.1.6"
```

Save this as `rank.py`:

```python
from omnievie_mlx import OmniEVIEMLX, maxsim

model = OmniEVIEMLX.load("Xylolabs/OmniEVIE-4B-MLX-8bit")
query = model.encode_query(["Which animal purrs?"])[0]
docs = ["Cats purr when they are content.", "The train leaves at nine."]
for text, vectors in zip(docs, model.encode_document(docs)):
    print(round(maxsim(query, vectors).item(), 2), text)
```

Run it. The first run downloads the 4.8 GiB model:

```sh
python rank.py
```

```text
10.69 Cats purr when they are content.
4.81 The train leaves at nine.
```

The higher score is the better match. The last digits can differ on your Mac: we got these with MLX on a Linux CPU.

[Encode and score](#encode-and-score) shows how to encode images, and [Convert](#convert) turns your own checkpoint into MLX weights. The `video` extra adds torch and torchvision, which the model's processor needs to load even for text. [CHANGELOG.md](CHANGELOG.md) lists the changes per release.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/omnievie-mlx for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
usage: convert.py [-h] --hf HF --out OUT [--q-bits {0,4,8}]
Ask me before you use sudo or download a model.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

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
