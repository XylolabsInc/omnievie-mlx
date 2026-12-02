# omnievie-mlx

omnievie-mlx runs [tencent/OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B), a multi-vector retrieval model for text, images, visual documents and video, in MLX on top of [mlx-vlm](https://github.com/Blaizzy/mlx-vlm). It follows the model's sentence-transformers pipeline: the Qwen3.5 backbone with bidirectional full-attention layers, the 2048-dimensional projection, per-token normalization, Matryoshka prefixes and MaxSim scoring, plus Tencent's optional query gate.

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

The gate takes the per-token unit vectors `encode_query` returns with `truncate_dim=64`, as Tencent's own encoder hands them to its gate; `gate.weights` raises `ValueError` for any other width.

## Convert

```sh
python -m omnievie_mlx.convert --hf /path/to/OmniEVIE-4B --out OmniEVIE-4B-MLX-8bit --q-bits 8 --q-embed
```

`--q-bits 8` or `4` quantizes the text decoder's linear projections (`--q-group N` sets the group size, default 64); `--q-embed` stores the token embedding at 8 bits; the vision tower, norms and projection stay bf16. `--q-bits 0` converts without quantization, except that `--q-embed` still stores the token embedding at 8 bits.

## License

MIT for this package (`LICENSE`). `gate.py` ports Tencent's OmniEVIE query gate, Copyright (C) 2026 Tencent, under the Apache License 2.0 (`LICENSE-APACHE-2.0`, `NOTICE`).
