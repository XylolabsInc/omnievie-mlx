<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `omnievie-mlx`. To install and try it, follow the quickstart in [README.md](README.md#quickstart-for-agents).

## Repository map

- `src/omnievie_mlx`: the model, the query gate and the `convert` command.
- `tests`: tests that download no model.
- [CHANGELOG.md](CHANGELOG.md): changes per release.

## Standard commands

In the quickstart's environment, with the `video` extra and pytest installed as shown there:

```sh
.venv/bin/python -m pytest -q tests
```

## Rules

- Ask the user before you download a model: the 8-bit one is 4.8 GiB.
- Loading a model needs Apple Silicon. On Linux only the install, `convert --help` and the tests run.
- The version is set in one place, and a test compares it with the release tag. Change it only in a release commit.
