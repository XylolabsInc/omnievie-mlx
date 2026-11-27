# Ported from Tencent's OmniEVIE (https://github.com/Tencent/OmniEVIE), Copyright (C) 2026 Tencent.
# Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0
# (LICENSE-APACHE-2.0 and NOTICE in this repository). Changes: rewritten for MLX arrays.
"""The optional salience_v1 query gate."""

import math
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open
from .model import normalize


def _zscore(x):
    std = mx.sqrt(mx.mean((x - mx.mean(x)) ** 2))
    return mx.where(
        std < 1e-6, mx.zeros_like(x), mx.clip((x - mx.mean(x)) / (std + 1e-5), -3, 3)
    )


def query_features(raw, unit, vision_mask, aug_mask, has_text):
    n = len(unit)
    z_norm = _zscore(mx.linalg.norm(raw, axis=-1))
    dev = mx.clip(
        1 - mx.sum(unit * normalize(mx.mean(unit, axis=0, keepdims=True)), axis=-1),
        0,
        2,
    )
    if n > 1:
        step = mx.clip(1 - mx.sum(unit[1:] * unit[:-1], axis=-1), 0, 2)
        jump = mx.concatenate([step, mx.zeros((1,))]) + mx.concatenate(
            [mx.zeros((1,)), step]
        )
        jump = jump * mx.array([1.0] + [0.5] * (n - 2) + [1.0])
        z_jump = _zscore(jump)
        idx = mx.arange(n)
        sim = sum(
            mx.sum(unit * unit[mx.clip(idx + offset, 0, n - 1)], axis=-1)
            for offset in (-8, -4, -2, 2, 4, 8)
        )
        unique = mx.clip(1 - sim / 6, 0, 2)
        pos = mx.arange(n) / (n - 1)
    else:
        z_jump = unique = pos = mx.zeros((n,))
    vision, aug = vision_mask.astype(mx.float32), aug_mask.astype(mx.float32)
    length = mx.full((n,), max(-1.5, min(2.0, math.log(max(n, 1) / 32) / 3)))
    return mx.stack(
        [
            z_norm,
            dev,
            _zscore(dev),
            z_jump,
            unique,
            vision if has_text else mx.zeros_like(vision),
            mx.zeros_like(vision) if has_text else vision,
            aug * (1 - vision),
            pos,
            length,
        ],
        axis=-1,
    )


class QueryGate:
    def __init__(self, mlp_w1, mlp_b1, mlp_w2, mlp_b2, dir_w, tau):
        self.w1, self.b1, self.w2, self.b2, self.dir_w = [
            x.astype(mx.float32) for x in (mlp_w1, mlp_b1, mlp_w2, mlp_b2, dir_w)
        ]
        self.tau = float(tau)

    @classmethod
    def load(cls, path):
        if not Path(path).exists():  # a Hugging Face repo id: fetch only the gate file
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(str(path), "query_gate.safetensors")
        path = Path(path)
        if path.is_dir():
            path /= "query_gate.safetensors"
        with safe_open(str(path), framework="numpy") as f:
            metadata = f.metadata() or {}
        if metadata.get("kind") != "salience_v1":
            raise ValueError("unsupported query gate")
        t = mx.load(str(path))
        return cls(
            *(t[k] for k in ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "dir_w")),
            float(metadata["tau"]),
        )

    def weights(self, raw, vision_mask, aug_mask, has_text):
        raw = raw.astype(mx.float32)
        if raw.shape[-1] != 64:
            raise ValueError("query gate requires the 64-dimensional head")
        unit = normalize(raw)
        feats = query_features(raw, unit, vision_mask, aug_mask, has_text)
        hidden = nn.silu(feats @ self.w1.T + self.b1)
        logit = (hidden @ self.w2.T + self.b2 + unit @ self.dir_w.T).squeeze(-1)
        mult = mx.maximum(mx.exp(self.tau * mx.tanh(logit)), 0.05)
        return mult * (len(unit) / mx.maximum(mult.sum(), 1e-6))
