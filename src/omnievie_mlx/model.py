"""OmniEVIE's bidirectional dense attention and causal DeltaNet backbone."""

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import Model as QwenModel


class Model(QwenModel):
    def __init__(self, config, output_dim):
        super().__init__(config)
        if hasattr(self.language_model, "lm_head"):
            self.language_model.lm_head = None
        self.custom_text_proj = nn.Linear(config.text_config.hidden_size, output_dim)

    def __call__(self, input_ids, pixel_values=None, lengths=None, **kwargs):
        """One unpadded sequence, or with lengths a right-padded batch of text rows."""
        if lengths is None and input_ids.shape[0] != 1:
            raise ValueError("OmniEVIE requires one unpadded sequence per forward")
        if lengths is not None and (
            pixel_values is not None or kwargs.get("pixel_values_videos") is not None
        ):
            raise ValueError("padded batches take text only")
        features = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        h = features.inputs_embeds
        positions = features.position_ids
        valid = keys = None
        if lengths is not None:
            # Right padding never reaches earlier tokens in the causal DeltaNet
            # layers; the bidirectional layers drop the pads as keys.
            valid = mx.arange(input_ids.shape[1]) < lengths[:, None]
            keys = valid[:, None, None, :]
        for layer in self.language_model.model.layers:
            mask = valid if layer.is_linear else keys
            h = layer(h, mask=mask, cache=None, position_ids=positions)
        h = self.language_model.model.norm(h)
        return self.custom_text_proj(h)


def normalize(x):
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
