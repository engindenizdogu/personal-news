"""Tests for pnews.exclude and its use in the graph build."""

from pathlib import Path

import pytest
import yaml

from pnews import exclude, graph


def write(tmp_path, items, version="t"):
    p = tmp_path / "ex.yml"
    p.write_text(yaml.safe_dump({"version": version, "items": items}))
    return p


def test_load_and_validate(tmp_path):
    ok = [{"item_id": "a" * 16, "reason": "report_section_page"},
          {"item_id": "b" * 16, "reason": "duplicate", "duplicate_of": "c" * 16}]
    assert exclude.load_exclusions(write(tmp_path, ok)) == {"a" * 16: "report_section_page", "b" * 16: "duplicate"}
    assert exclude.load_exclusions(None) == {}
    for bad in ([{"item_id": "x", "reason": "duplicate"}], [{"item_id": "a" * 16, "reason": "low_rating"}],
                [{"item_id": "a" * 16, "reason": "duplicate"}], ok + ok[:1]):
        with pytest.raises(ValueError):
            exclude.load_exclusions(write(tmp_path, bad))


def test_real_list_loads_and_is_in_the_split():
    ex = exclude.load_exclusions(Path("config/exclude.yml"))
    split_ids = {l.split('"item_id": "')[1][:16] for l in Path("data/splits/split_v1.jsonl").read_text().splitlines()}
    assert ex and set(ex) <= split_ids


def test_graph_build_drops_excluded_items(tmp_path):
    import json

    items = [{"item_id": f"{c * 16}", "source_id": "a", "title": c, "published_at": f"2026-11-0{n}T00:00:00+00:00"}
             for n, c in enumerate("abcd", start=1)]
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (tmp_path / "ent.jsonl").write_text("".join(json.dumps({"item_id": i["item_id"], "entities": []}) + "\n" for i in items))
    (tmp_path / "feeds.yml").write_text(yaml.safe_dump({"feeds": [{"id": "a", "name": "A", "url": "https://a.example/rss"}]}))
    parts = ["train", "train", "validation", "test"]
    (tmp_path / "split.jsonl").write_text("".join(
        json.dumps({"item_id": i["item_id"], "source_id": "a", "published_at": i["published_at"], "split": sp}) + "\n"
        for i, sp in zip(items, parts)))
    ex = write(tmp_path, [{"item_id": "d" * 16, "reason": "duplicate", "duplicate_of": "a" * 16}])
    cfg = {"version": "t", "seed": 1, "split_file": str(tmp_path / "split.jsonl"), "exclude_file": str(ex)}
    data, nodes = graph.build_from_config(cfg, tmp_path / "items.jsonl", tmp_path / "ent.jsonl", tmp_path / "feeds.yml")
    assert [i["id"] for i in nodes["item"]] == ["a" * 16, "b" * 16, "c" * 16]
    assert data["item"].test_mask.sum().item() == 0 and nodes["excluded_items"] == 1
    assert "1 items on the exclusion list left out" in graph.stats_markdown(graph.compute_stats(data, nodes), "t")
