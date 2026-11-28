"""Tests for pnews.embed with a fake encoder (no model download)."""

from pathlib import Path

import numpy as np

from pnews import embed

CFG = {"version": "t", "model": "fake", "revision": "r1", "prefix": "classification: ", "max_input_words": 3,
       "normalize": True, "batch_size": 2, "device": "cpu"}


class FakeModel:
    max_seq_length = 8
    calls: list = []

    def __init__(self):
        self.tokenizer = lambda s: {"input_ids": s.split()}

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kw):
        FakeModel.calls.extend(texts)
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)


def factory(cfg, device):
    return FakeModel()


def items():
    return [{"item_id": "a", "title": "  First   title ", "summary": "short summary"},
            {"item_id": "b", "title": "Second", "summary": ""}]


def test_item_text_uses_article_and_cuts_words():
    text, inp = embed.item_text(items()[0], {"text": "one two three four five"}, 3)
    assert text == "First title\n\none two three" and inp["truncated"] and inp["text_source"] == "article"
    text, inp = embed.item_text(items()[1], None, 3)
    assert text == "Second" and inp["text_source"] == "title_only"


def test_rows_in_input_order_with_prefix_and_reuse(tmp_path: Path):
    FakeModel.calls = []
    res = embed.run(CFG, items(), {}, tmp_path, model_factory=factory)
    assert (res["embedded"], res["reused"]) == (2, 0)
    assert all(c.startswith("classification: ") for c in FakeModel.calls)
    vec, index = embed.load_embeddings(tmp_path, "t")
    assert index == {"a": 0, "b": 1}
    assert vec[0, 0] == len("classification: First title\n\nshort summary")
    assert res["max_tokens_hit"] == 0  # "classification: First title short summary" is 5 tokens <= 8

    FakeModel.calls = []
    changed = items()
    changed[1]["summary"] = "now with text"
    res = embed.run(CFG, changed, {}, tmp_path, model_factory=factory)
    assert (res["embedded"], res["reused"]) == (1, 1) and FakeModel.calls == ["classification: Second\n\nnow with text"]


def test_settings_change_reembeds_everything(tmp_path: Path):
    embed.run(CFG, items(), {}, tmp_path, model_factory=factory)
    res = embed.run({**CFG, "prefix": "clustering: "}, items(), {}, tmp_path, model_factory=factory)
    assert res["embedded"] == 2


def test_real_config_loads():
    cfg = embed.load_config(Path("config/embed.yml"))
    assert cfg["max_input_words"] == 2500 and len(cfg["revision"]) == 40
