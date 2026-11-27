import json
import mlx.core as mx
from PIL import Image
from transformers.models.qwen3_vl import Qwen3VLProcessor
from .convert import make_model, quantize_model, resolve, weight_files
from .model import normalize


def maxsim(q, d, weights=None):
    scores = mx.max(q @ d.T, axis=-1)
    return mx.sum(scores if weights is None else scores * weights)


class OmniEVIEMLX:
    def __init__(self, model, processor):
        self.model, self.processor = model, processor

    @classmethod
    def load(cls, path):
        path = resolve(path)
        config = json.loads((path / "config.json").read_text())
        model = make_model(config)
        weights = {}
        for file in weight_files(path):
            weights.update(mx.load(str(file)))
        if config.get("quantization"):
            q = config["quantization"]
            quantize_model(model, q["bits"], q["group_size"], weights=weights)
        model.load_weights(list(weights.items()), strict=True)
        model.eval()
        processor = Qwen3VLProcessor.from_pretrained(str(path), local_files_only=True)
        processor.image_processor.size = {
            "shortest_edge": 65536,
            "longest_edge": 4194304,
        }
        return cls(model, processor)

    def _encode(self, items, task, truncate_dim, prompt=None, masks=False):
        if truncate_dim is not None and truncate_dim not in (
            64,
            128,
            256,
            512,
            1024,
            2048,
        ):
            raise ValueError("invalid Matryoshka dimension")
        if isinstance(items, (str, Image.Image, dict)):
            items = [items]
        result = []
        for item in items:
            item = (
                {"text": item}
                if isinstance(item, str)
                else {"image": item}
                if isinstance(item, Image.Image)
                else item
            )
            text, image, video = (
                item.get("text", ""),
                item.get("image"),
                item.get("video"),
            )
            content = []
            if image is not None:
                content.append({"type": "image"})
            if video is not None:
                content.append({"type": "video"})
            if text:
                content.append({"type": "text", "text": text})
            messages = [{"role": "user", "content": content}]
            if task == "query" and prompt:
                messages.insert(0, {"role": "system", "content": prompt})
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, task=task
            )
            args = {"text": [rendered], "return_tensors": "np", "truncation": False}
            if image is not None:
                args["images"] = [image.convert("RGB")]
            if video is not None:
                args.update(
                    videos=[video],
                    do_sample_frames=False,
                    video_metadata=[
                        {
                            "fps": 1.0,
                            "total_num_frames": len(video),
                            "frames_indices": list(range(len(video))),
                            "duration": float(len(video)),
                        }
                    ],
                )
            batch = self.processor(**args)
            batch = {k: mx.array(v) for k, v in batch.items() if k != "attention_mask"}
            raw = self.model(**batch)[0]
            vec = normalize(raw[:, :truncate_dim] if truncate_dim else raw)
            if not masks:
                result.append(vec)
                continue
            ids = batch["input_ids"][0]
            cfg = self.model.config
            vision = (ids == cfg.image_token_id) | (ids == cfg.video_token_id)
            aug = ids == self.processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
            result.append((vec, vision, aug, bool(text and text.strip())))
        return result

    def encode_query(
        self,
        items,
        truncate_dim=None,
        prompt=None,
        prompt_name=None,
        return_masks=False,
    ):
        """Per-token unit vectors; with return_masks, (vectors, vision_mask, aug_mask, has_text) for QueryGate.weights."""
        if prompt_name == "query_video":
            prompt = "Retrieve the most relevant video for the user's request."
        elif prompt_name is not None:
            raise ValueError(f"unknown prompt_name {prompt_name!r}")
        return self._encode(items, "query", truncate_dim, prompt, return_masks)

    def encode_document(self, items, truncate_dim=None):
        return self._encode(items, "document", truncate_dim)
