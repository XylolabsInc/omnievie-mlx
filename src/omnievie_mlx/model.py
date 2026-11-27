"""OmniEVIE's bidirectional dense attention and causal DeltaNet backbone."""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import Model as QwenModel, ModelConfig


class Model(QwenModel):
    def __init__(self, config, output_dim):
        super().__init__(config)
        if hasattr(self.language_model, "lm_head"):
            self.language_model.lm_head = None
        self.custom_text_proj = nn.Linear(config.text_config.hidden_size, output_dim)

    def __call__(self, input_ids, pixel_values=None, **kwargs):
        if input_ids.shape[0] != 1:
            raise ValueError("OmniEVIE requires one unpadded sequence per forward")
        features = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        h = features.inputs_embeds
        positions = features.position_ids
        for layer in self.language_model.model.layers:
            h = layer(h, mask=None, cache=None, position_ids=positions)
        h = self.language_model.model.norm(h)
        return self.custom_text_proj(h)


def normalize(x):
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
