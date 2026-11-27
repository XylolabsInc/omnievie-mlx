# Changelog

## 0.1.1 (2026-11-28)

- `convert` refuses to write into its source directory.
- `convert` copies every processor, tokenizer and chat-template file the source has, and clears stale copies on reconversion.
- `convert` and `load` reject a non-positive quantization group size and an embedding width the group size does not divide.
- `convert` drops its temporary weight dictionaries once the weights are loaded.
- The README's video install line is a runnable command.
- Code formatted with ruff; `ruff check` and `ruff format --check` pass.

## 0.1.0 (2026-11-28)

- First release: OmniEVIE-4B per-token vectors in MLX on mlx-vlm (bidirectional full-attention layers, the 2048-dim projection, Matryoshka prefixes, MaxSim), Tencent's query gate, and a converter with 8-bit and 4-bit decoder quantization.
