"""Tests for the rating form: logic in pnews.rating, and the Streamlit page via AppTest."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from pnews import rating

CFG = {"form_version": "f1", "rater": "author", "labels": {"more_like_this": "More", "neutral": "Neutral", "show_less": "Less"}}


def test_queue_is_seeded_test_only_and_order_independent():
    rows = [{"item_id": f"i{n}", "split": "test" if n % 2 else "train"} for n in range(20)]
    q = rating.build_queue(rows, 626)
    assert sorted(q) == sorted(f"i{n}" for n in range(1, 20, 2))
    assert q == rating.build_queue(list(reversed(rows)), 626) and q != rating.build_queue(rows, 1)


def test_record_appends_and_last_rating_wins(tmp_path):
    path = tmp_path / "r.jsonl"
    t0 = datetime(2026, 11, 28, tzinfo=timezone.utc)
    rating.record(path, CFG, "a", "neutral", 0, 3.21, "h", now=t0)
    rating.record(path, CFG, "a", "more_like_this", 0, 1.0, "h", now=t0)
    assert len(path.read_text().splitlines()) == 2  # history kept
    assert rating.load_ratings(path)["a"]["rating"] == "more_like_this"
    with pytest.raises(ValueError):
        rating.record(path, CFG, "a", "maybe", 0, None, "h")


def test_next_unrated_wraps_around():
    q = ["a", "b", "c"]
    assert rating.next_unrated(q, {"a": 1}, 0) == 1
    assert rating.next_unrated(q, {"b": 1, "c": 1}, 1) == 0
    assert rating.next_unrated(q, {"a": 1, "b": 1, "c": 1}) is None


def test_untrusted_text_and_urls():
    assert rating.md_escape("# Hi *there* [x](javascript:y)") == r"\# Hi \*there\* \[x\]\(javascript:y\)"
    assert rating.safe_url("https://e.com/a") == "https://e.com/a"
    assert rating.safe_url("javascript:alert(1)") is None and rating.safe_url(None) is None


def test_form_data_matches_labeller_input():
    cfg = rating.load_config(Path("config/rating.yml"))
    data = rating.load_form_data(cfg, Path("config/feeds.yml"), Path("data/items.jsonl"), Path("data/content.jsonl"))
    split = [json.loads(l) for l in open(cfg["split_file"])]
    assert len(data["queue"]) == sum(r["split"] == "test" for r in split)
    first = data["items"][data["queue"][0]]
    assert first["title"] and first["text"] and len(first["text"].split()) <= 2500


def test_app_renders_and_saves_a_click(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    cfg = yaml.safe_load(Path("config/rating.yml").read_text())
    cfg["ratings_file"] = str(tmp_path / "ratings.jsonl")
    cfg_path = tmp_path / "rating.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("PNEWS_RATING_CONFIG", str(cfg_path))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "rate.py"), default_timeout=60).run()
    assert not at.exception
    assert "Item 1 of" in at.caption[0].value
    at.button(key="rate_neutral").click().run()
    assert not at.exception
    saved = rating.load_ratings(Path(cfg["ratings_file"]))
    assert list(saved.values())[0]["rating"] == "neutral"
    assert "Item 2 of" in at.caption[0].value  # moved on to the next unrated item
