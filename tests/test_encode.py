import zlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image
from test_tiny import tiny_config
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

from omnievie_mlx.convert import make_model
from omnievie_mlx.encode import OmniEVIEMLX

IMAGE, START, END, AUG = 120, 122, 123, 127


class FakeProcessor:
    """Words become fixed token ids; an image adds its placeholder tokens and pixels."""

    tokenizer = SimpleNamespace(pad_token_id=1, convert_tokens_to_ids=lambda token: AUG)

    def __init__(self):
        self.images = Qwen2VLImageProcessor(
            size={"shortest_edge": 4096, "longest_edge": 4096},
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
        )

    def apply_chat_template(self, messages, tokenize, task):
        parts = [
            m["content"] if isinstance(m["content"], str) else "" for m in messages
        ]
        for message in messages:
            for part in (
                message["content"] if not isinstance(message["content"], str) else []
            ):
                parts.append(
                    part.get("text", "<image>" if part["type"] == "image" else "")
                )
        return f"{task} " + " ".join(parts) + " end"

    def __call__(self, text, return_tensors, truncation, images=None):
        words = [w for w in text[0].split() if w != "<image>"]
        ids = [zlib.crc32(w.encode()) % 100 + 2 for w in words] + [AUG]
        out = {}
        if images is not None:
            out = self.images(images=images[0], return_tensors="np")
            ids = [START, *[IMAGE] * 4, END, *ids]
        out["input_ids"] = np.array([ids], dtype=np.int64)
        out["attention_mask"] = np.ones((1, len(ids)), dtype=np.int64)
        return out


@pytest.fixture(scope="module")
def encoder():
    mx.set_default_device(mx.cpu)
    config = tiny_config().to_dict()
    config.update(dim=64, head_dims=[64])
    model = make_model(config)
    model.eval()
    return OmniEVIEMLX(model, FakeProcessor())


TEXTS = [
    "one two three four five six seven",
    "one",
    "one two three",
    "alpha beta gamma delta epsilon",
    "one two three",
    "zeta eta",
]
IMAGE_ITEM = Image.fromarray(
    np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
)


def same(a, b):
    assert a.shape == b.shape
    cosine = np.sum(np.array(a) * np.array(b), axis=-1)
    assert cosine.min() > 0.9999


@pytest.mark.parametrize("batch_size", [2, 3, 4, 10])
@pytest.mark.parametrize("task", ["encode_query", "encode_document"])
def test_text_batches_match_single_runs(encoder, task, batch_size):
    encode = getattr(encoder, task)
    want = encode(TEXTS)
    got = encode(TEXTS, batch_size=batch_size)
    assert len(got) == len(TEXTS)
    for g, w in zip(got, want):
        same(g, w)
    assert len({g.shape[0] for g in got}) > 1  # the lengths differ, in input order


def test_query_prompt_and_prefix_with_batches(encoder):
    want = encoder.encode_query(TEXTS, truncate_dim=64, prompt="Find it")
    got = encoder.encode_query(TEXTS, truncate_dim=64, prompt="Find it", batch_size=4)
    for g, w in zip(got, want):
        same(g, w)


def test_mixed_text_and_image_inputs(encoder):
    items = [
        TEXTS[0],
        IMAGE_ITEM,
        TEXTS[1],
        {"image": IMAGE_ITEM, "text": "one two"},
        TEXTS[2],
    ]
    want = encoder.encode_document(items)
    got = encoder.encode_document(items, batch_size=2)
    assert [g.shape for g in got] == [w.shape for w in want]
    for g, w in zip(got, want):
        same(g, w)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_masks_with_batches(encoder, batch_size):
    items = [TEXTS[0], IMAGE_ITEM, TEXTS[1], TEXTS[5]]
    want = encoder.encode_query(items, return_masks=True)
    got = encoder.encode_query(items, return_masks=True, batch_size=batch_size)
    assert len(got) == len(want)
    for (vec, vision, aug, has_text), (wvec, wvision, waug, whas) in zip(got, want):
        same(vec, wvec)
        assert np.array_equal(np.array(vision), np.array(wvision))
        assert np.array_equal(np.array(aug), np.array(waug))
        assert has_text is whas
    assert [bool(np.array(v).any()) for _, v, _, _ in got] == [
        False,
        True,
        False,
        False,
    ]
    assert all(np.array(a).any() for _, _, a, _ in got)


@pytest.mark.parametrize("batch_size", [1, 2, 5])
def test_empty_and_single_inputs(encoder, batch_size):
    assert encoder.encode_document([], batch_size=batch_size) == []
    assert encoder.encode_query([], batch_size=batch_size, return_masks=True) == []
    (got,) = encoder.encode_document(TEXTS[0], batch_size=batch_size)
    same(got, encoder.encode_document([TEXTS[0]])[0])
    (got,) = encoder.encode_document([TEXTS[0]], batch_size=batch_size)
    same(got, encoder.encode_document([TEXTS[0]])[0])


@pytest.mark.parametrize("batch_size", [2.0, 2.5, "2", None, 0, -1])
def test_batch_size_must_be_an_integer_of_at_least_one(encoder, batch_size):
    with pytest.raises(ValueError, match="batch_size must be"):
        encoder.encode_document(TEXTS, batch_size=batch_size)
    with pytest.raises(ValueError, match="batch_size must be"):
        encoder.encode_query([], batch_size=batch_size)


def test_batch_size_takes_numpy_integers(encoder):
    got = encoder.encode_document(TEXTS, batch_size=np.int64(2))
    for g, w in zip(got, encoder.encode_document(TEXTS)):
        same(g, w)
