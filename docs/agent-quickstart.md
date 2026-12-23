# Set up omnievie-mlx with a coding agent

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/omnievie-mlx for me.
1. Read its README.md, AGENTS.md and docs/agent-quickstart.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow the steps in docs/agent-quickstart.md with the release they name.
4. Run the smoke test. It should end with:
   usage: convert.py [-h] --hf HF --out OUT [--q-bits {0,4,8}]
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo or download a model.
```

Then ask for what you need, for example:

- "Download the 8-bit model and rank the images in a folder against a text query."
- "Convert my own OmniEVIE checkpoint to 4 bits."

Installing and testing need no model. Encoding needs a Mac with Apple Silicon and a 4.8 GiB download, and the agent asks before it downloads. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](../AGENTS.md) has the rules for working on the code.

## Steps

Use Apple Silicon for model runs; on a Linux CPU they work but are slow. The install, smoke test and tests also run on Linux x86_64 with `mlx[cpu]==0.33.0` in place of `mlx==0.33.0` and torch from `https://download.pytorch.org/whl/cpu`.

```sh
uname -sm                  # Darwin arm64
sw_vers -productVersion    # 15.0 or newer: mlx 0.33.0 has macOS wheels for 15, 26 and 27 only
uv --version               # any uv; it fetches CPython 3.13 below (pyproject: requires-python >= 3.13)
df -Pk . | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok; the 8-bit model is 4.8 GiB
```

Install release v0.1.6. The pins are what uv resolved for macOS 15 arm64 and Python 3.13 on 2026-12-21:

```sh
git clone --branch v0.1.6 --depth 1 https://github.com/XylolabsInc/omnievie-mlx
cd omnievie-mlx
uv venv --python 3.13 .venv
uv pip install --python .venv "mlx==0.33.0" "mlx-vlm==0.8.5" "transformers==5.27.1" -e .
```

Smoke test, no model download:

```sh
COLUMNS=80 .venv/bin/python -m omnievie_mlx.convert --help | head -1
# usage: convert.py [-h] --hf HF --out OUT [--q-bits {0,4,8}]
```

Tests, no model download (they need torch from the `video` extra):

```sh
uv pip install --python .venv "torch==2.16.0" "torchvision==0.29.2" "pytest==9.2.0" -e ".[video]"
.venv/bin/python -m pytest -q tests   # last line: 25 passed, 1 skipped in <seconds>
```

Needs Apple Silicon:

```sh
.venv/bin/python -c 'import mlx.core as mx; print(mx.default_device())'   # Device(gpu, 0)
```

Then run the encode example at the top of the [README](../README.md) with `.venv/bin/python`. Loading the model needs torch and torchvision, so install the `video` extra as for the tests. The first `OmniEVIEMLX.load` downloads 4.8 GiB.

Common failures:

- `has no wheels with a matching platform tag` for `mlx` → macOS older than 15 or an Intel Mac; mlx 0.33.0 needs macOS 15+ on arm64.
- `undefined symbol: _PyThreadState_UncheckedGet` from another Python's `libtorch_python.so` → unset the `LD_LIBRARY_PATH` and `PYTHONPATH` that point at it.
- `Qwen3VLVideoProcessor requires PyTorch` from `OmniEVIEMLX.load`, or `ModuleNotFoundError: No module named 'torch'` → loading the model and running the tests need `-e ".[video]"`.
- `ValueError: query gate requires the 64-dimensional head` → encode the query with `truncate_dim=64` before `gate.weights`.
- `ValueError: source and output directories must be different` → pass `convert` an `--out` other than `--hf`.

Outputs: the environment is `.venv/` in the clone. `OmniEVIEMLX.load("<repo id>")` and `QueryGate.load` download to the Hugging Face cache (`~/.cache/huggingface/hub`, or `$HF_HOME/hub`). `convert` writes to `--out`. pytest keeps temporary files in `./pytest-tmp`.
