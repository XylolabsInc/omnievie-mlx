# Changelog

## 0.1.6 (2026-12-21)

- `python -m omnievie_mlx.convert` no longer warns that `omnievie_mlx.convert` is already in `sys.modules`: the package loads `OmniEVIEMLX`, `QueryGate` and `maxsim` on first use, so `import omnievie_mlx` no longer imports MLX.
- `omnievie_mlx.__version__` is the single version source; `pyproject.toml` reads it, and a test checks it against the installed metadata and, at a release tag, the tag.

## 0.1.5 (2026-12-20)

- The package is licensed under Apache-2.0 instead of MIT (`license = "Apache-2.0"`); `gate.py` keeps Tencent's Apache-2.0 notice.

## 0.1.4 (2026-11-28)

- A `batch_size` that is not an integer (such as `2.0`) raises `ValueError` instead of a `TypeError` from `range`.

## 0.1.3 (2026-11-28)

- `batch_size` runs text-only queries and documents in padded batches.
- The scoring example in the README stacks the MaxSim scores and reads them with one `tolist()` call instead of an `.item()` per document.

## 0.1.2 (2026-11-28)

- The query-gate example in the README runs on its own and says which vectors the gate takes.
- `python -m omnievie_mlx.convert --help` describes every option; the README names `--q-group`.
- Package metadata declares `MIT AND Apache-2.0`, ships LICENSE, LICENSE-APACHE-2.0 and NOTICE, and uses the README.
- The 0.1.1 entry on quantization checks now says when they apply.

## 0.1.1 (2026-11-28)

- `convert` refuses to write into its source directory.
- `convert` copies every processor, tokenizer and chat-template file the source has, and clears stale copies on reconversion.
- When quantization is enabled, `convert` and `load` reject a non-positive group size; when the token embedding is quantized, also an embedding width the group size does not divide.
- `convert` drops its temporary weight dictionaries once the weights are loaded.
- The README's video install line is a runnable command.

## 0.1.0 (2026-11-28)

- First release: OmniEVIE-4B per-token vectors in MLX on mlx-vlm (bidirectional full-attention layers, the 2048-dim projection, Matryoshka prefixes, MaxSim), Tencent's query gate, and a converter with 8-bit and 4-bit decoder quantization.
