"""Tests for pnews.split: freeze, per-source cap, per-source time split."""

from pathlib import Path

from pnews import split

CFG = {"version": "t", "freeze_at": "2026-11-28T05:00:00Z", "cap_per_source": 4,
       "fractions": {"validation": 0.25, "test": 0.25}}


def item(i, src, day, seen="2026-11-27T21:00:00+00:00"):
    return {"item_id": f"{src}{i:02d}", "source_id": src, "published_at": f"2026-11-{day:02d}T10:00:00+00:00",
            "first_seen_at": seen}


def test_split_counts():
    assert split.split_counts(100, 0.15, 0.25) == (60, 15, 25)
    assert split.split_counts(10, 0.15, 0.25) == (5, 2, 3)  # half up: 2.5 -> 3, 1.5 -> 2
    assert split.split_counts(2, 0.15, 0.25) == (1, 0, 1)
    assert split.split_counts(1, 0.15, 0.25) == (1, 0, 0)  # a lone item stays in train


def test_cap_keeps_most_recent_and_test_is_newest():
    items = [item(d, "a", d) for d in range(1, 7)]  # 6 items, published Nov 1..6
    rows = split.make_split(items, CFG)
    assert [r["item_id"] for r in rows] == ["a03", "a04", "a05", "a06"]  # most recent 4 of 6
    assert [r["split"] for r in rows] == ["train", "train", "validation", "test"]


def test_freeze_excludes_later_collections_and_split_is_per_source():
    items = [item(1, "a", 1), item(2, "a", 2), item(3, "a", 20, seen="2026-11-29T01:00:00+00:00"),
             item(1, "b", 25), item(2, "b", 26)]
    rows = split.make_split(items, CFG)
    assert "a03" not in {r["item_id"] for r in rows}  # collected after the freeze
    by = {r["item_id"]: r["split"] for r in rows}
    assert by["a02"] == "test" and by["b02"] == "test"  # each source's newest item, not a global date
    assert by["a01"] == "train" and by["b01"] == "train"


def test_ties_broken_by_item_id_and_input_order_does_not_matter():
    items = [item(i, "a", 5) for i in range(4)]
    assert split.make_split(items, CFG) == split.make_split(list(reversed(items)), CFG)


def test_real_config_loads():
    cfg = split.load_config(Path("config/split.yml"))
    assert cfg["cap_per_source"] == 150 and cfg["fractions"]["test"] == 0.25
