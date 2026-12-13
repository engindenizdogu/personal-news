"""Tests for pnews.feed on a small synthetic world in a temp folder (no real data, no API calls)."""

import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from pnews import feed

FREEZE = "2026-11-28T05:00:00Z"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def world(tmp: Path) -> dict:
    """30 old items (sources a, b; split train 0-17, validation 18-23, test 24-29, the test items
    rated), 10 new items, a new Pew section page and a new cross-post of item 0."""
    rng = np.random.default_rng(0)
    feeds = [{"id": s, "name": s.upper(), "url": f"https://{s}/f"} for s in ("a", "b", "pew")]
    n_old, n_new = 30, 10
    emb = rng.normal(size=(n_old + n_new + 2, 8)).astype(np.float32)
    emb[-1] = emb[0]  # the cross-post
    items, ents, topics, persona, split, ratings, content = [], [], [], [], [], [], []
    for k in range(n_old + n_new + 2):
        iid = f"{k:016x}"
        src = "pew" if k == n_old + n_new else "ab"[k % 2]
        new = k >= n_old
        title = "Methodology" if src == "pew" else f"Item {k}"
        items.append({"item_id": iid, "source_id": src, "title": title, "summary": f"Summary {k}",
                      "url": f"https://{src}/{k}", "published_at": f"2026-{11 if not new else 12}-{1 + k % 28:02d}T00:00:00+00:00",
                      "first_seen_at": "2026-11-20T00:00:00Z" if not new else "2026-12-01T00:00:00Z"})
        ents.append({"item_id": iid, "status": "ok", "entities": [{"entity_id": f"organization:e{k % 5}", "name": f"E{k % 5}",
                                                                  "type": "organization"}]})
        t = f"t{k % 2}"
        topics.append({"item_id": iid, "status": "ok", "topics": [t], "probs": {"t0": 0.9 if t == "t0" else 0.1,
                                                                               "t1": 0.9 if t == "t1" else 0.1}})
        content.append({"item_id": iid, "text": f"Text of item {k}."})
        if not new:
            pos = bool(emb[k, 0] > 0)
            persona.append({"item_id": iid, "label": "more_like_this" if pos else "neutral",
                            "probs": {"more_like_this": 0.8 if pos else 0.2}})
            split.append({"item_id": iid, "split": "train" if k < 18 else "validation" if k < 24 else "test"})
            if k >= 24:
                ratings.append({"item_id": iid, "rating": "more_like_this" if pos else "show_less",
                                "rated_at": "2026-11-28T10:00:00+00:00"})
    (tmp / "exclude.yml").write_text("version: x\nitems: []\n")
    (tmp / "split.yml").write_text(f'freeze_at: "{FREEZE}"\n')
    (tmp / "decisions.yml").write_text("max_input_words: 50\n")
    models = {"version": "t", "labels": str(_write_jsonl(tmp / "persona.jsonl", persona)), "seeds": [1, 2],
              "models": [{"name": "source_only", "kind": "source_only", "grid": {"alpha": [1.0]}},
                         {"name": "logreg_emb", "kind": "logreg", "params": {"features": "emb"}, "grid": {"C": [0.1, 1.0]}},
                         {"name": "label_propagation", "kind": "label_propagation", "params": {"weighted": True},
                          "grid": {"alpha": [0.7], "num_layers": [10]}}]}
    (tmp / "models.yml").write_text(yaml.safe_dump(models))
    gcfg = {"split_file": str(_write_jsonl(tmp / "split.jsonl", split)), "exclude_file": str(tmp / "exclude.yml"),
            "min_entity_items": 1, "max_entity_share": None, "similar": {"k": 3, "min_cosine": None}}
    (tmp / "graph.yml").write_text(yaml.safe_dump(gcfg))
    (tmp / "results_v1.json").write_text(json.dumps(
        {"models": {"logreg_emb": {"selected": {"C": 1.0}, "test": {"reader": {"pr_auc": [0.5, 0.0]}}}}}))
    cfg = feed.load_config(Path("config/feed.yml"))
    cfg.update(models_config=str(tmp / "models.yml"), graph_config=str(tmp / "graph.yml"),
               split_config=str(tmp / "split.yml"), results_v1=str(tmp / "results_v1.json"), v1_model="logreg_emb",
               versions_dir=str(tmp / "versions"), feedback_file=str(tmp / "feedback" / "feedback.jsonl"),
               shown_file=str(tmp / "feedback" / "shown.jsonl"), feed_dir=str(tmp / "feed"), page_size=4,
               v1_predictions=str(tmp / "predictions.jsonl"),  # absent: the v1 check is skipped (tested separately)
               discovery_every=4, discovery_offset=1)
    inputs = {"gcfg": gcfg, "items": items, "entities": ents, "topics": topics,
              "topic_list": [{"id": "t0"}, {"id": "t1"}], "feeds": feeds, "emb": emb,
              "index": {i["item_id"]: k for k, i in enumerate(items)}}
    paths = {"content": _write_jsonl(tmp / "content.jsonl", content), "input_config": tmp / "decisions.yml"}
    return {"cfg": cfg, "inputs": inputs, "paths": paths, "ratings": _write_jsonl(tmp / "ratings.jsonl", ratings),
            "new": [f"{k:016x}" for k in range(n_old, n_old + n_new)], "items": {i["item_id"]: i for i in items}}


def at(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


# ---------------------------------------------------------------- pure functions


def test_team_draft_takes_each_item_once_and_alternates():
    a, b = list("abcdefgh"), list("hgfedcba")
    out = feed.team_draft(a, b, random.Random(1))
    assert sorted(i for i, _ in out) == sorted(a)
    for k in range(2, len(out) + 1, 2):  # after every full round both teams have the same count
        teams = [t for _, t in out[:k]]
        assert teams.count("A") == teams.count("B")
    assert out == feed.team_draft(a, b, random.Random(1))
    assert feed.team_draft(a, None, random.Random(1)) == [(i, "A") for i in a]


def test_arrange_puts_random_items_at_fixed_positions():
    pool = [f"i{k}" for k in range(12)]
    scores = {"v2": {i: k for k, i in enumerate(pool)}, "v1": {i: -k for k, i in enumerate(pool)}}
    out = feed.arrange(pool, scores, ["v2", "v1"], seed=3, every=5, offset=2)
    assert sorted(r["item_id"] for r in out) == sorted(pool)
    assert [r["position"] for r in out if r["slot"] == "random"] == [3, 8]
    assert {r["slot"] for r in out} == {"v2", "v1", "random"}
    first_v2 = next(r["item_id"] for r in out if r["slot"] == "v2")
    assert first_v2 == "i11"  # v2's top item


def test_exclude_new_section_pages_and_cross_posts():
    emb = np.array([[1, 0], [0, 1], [1, 0.001], [0.7, 0.7]], dtype=np.float32)
    index = {"old": 0, "sec": 1, "dup": 2, "ok": 3}
    new = [{"item_id": "sec", "source_id": "pew", "title": " Acknowledgements ", "first_seen_at": "x"},
           {"item_id": "dup", "source_id": "a", "title": "Same post", "first_seen_at": "x"},
           {"item_id": "ok", "source_id": "pew", "title": "A real Pew report on methodology debates", "first_seen_at": "x"}]
    rules = feed.load_config(Path("config/feed.yml"))["exclude_rules"]
    assert feed.exclude_new(new, ["old"], emb, index, rules) == {"sec": "report_section_page", "dup": "duplicate"}


# ---------------------------------------------------------------- the whole cycle


def test_rebuild_rate_train_rebuild(tmp_path):
    w = world(tmp_path)
    cfg, inputs, paths = w["cfg"], w["inputs"], w["paths"]
    quiet = lambda *a, **k: None

    # 1. v1 only: the new items minus the section page and the cross-post; random slot at position 2.
    snap = feed.rebuild(cfg, now=at(2), inputs=inputs, ratings_path=w["ratings"], paths=paths, log=quiet)
    assert snap["live"] == ["v1"] and snap["window"] == "v1"
    assert sorted(snap["excluded"].values()) == ["duplicate", "report_section_page"]
    assert sorted(r["item_id"] for r in snap["order"]) == sorted(w["new"])
    assert [r["position"] for r in snap["order"] if r["slot"] == "random"] == [2, 6, 10]
    v1_items = [r["item_id"] for r in snap["order"] if r["slot"] == "v1"]
    assert v1_items == sorted(v1_items, key=lambda i: -snap["scores"]["v1"][i])
    v1 = feed.load_version(Path(cfg["versions_dir"]) / "v1")
    assert v1["params"]["C"] == 1.0 and {r["origin"] for r in v1["labels"]} == {"persona"}
    assert all(feed.model_path(Path(cfg["versions_dir"]) / "v1", "logreg", s).exists() for s in v1["seeds"])

    # 2. Rate the three newest new items of each source (the newest one more_like_this).
    assert feed.log_shown(cfg, snap, [r["item_id"] for r in snap["order"][:4]], now=at(2)) == 4
    assert feed.log_shown(cfg, snap, [r["item_id"] for r in snap["order"][:4]], now=at(2)) == 0  # once per window
    rated = []
    for src in ("a", "b"):
        ids = sorted((i for i in w["new"] if w["items"][i]["source_id"] == src),
                     key=lambda i: w["items"][i]["published_at"])[-3:]
        for n, iid in enumerate(ids):
            feed.record_rating(cfg, snap, iid, "more_like_this" if n == 2 else "show_less", now=at(2, 13))
            rated.append(iid)
    with pytest.raises(ValueError):
        feed.record_rating(cfg, snap, w["new"][0], "love_it")

    # 3. v2: reader ratings (old test items + feed) and persona labels on unrated old items.
    d = feed.train_next(cfg, now=at(3), inputs=inputs, ratings_path=w["ratings"], log=quiet)
    v2 = feed.load_version(d)
    assert v2["version"] == "v2" and v2["reader_weight"] in cfg["reader_weight"]
    labels = {r["item_id"]: r for r in v2["labels"]}
    assert all(labels[i]["origin"] == "reader" for i in rated)
    newest = [max((i for i in labels if labels[i]["origin"] == "reader" and w["items"][i]["source_id"] == s),
                  key=lambda i: w["items"][i]["published_at"]) for s in ("a", "b")]
    assert all(labels[i]["part"] == "validation" for i in newest)
    assert sum(r["origin"] == "persona" for r in v2["labels"]) == 30 - 6  # old items minus the rated test items
    cands = json.loads((d / "candidates.json").read_text())
    assert len(cands) == 2 * len(cfg["reader_weight"])  # label propagation is not a candidate
    assert "label_propagation" not in {c["model"] for c in cands}

    # A rating after the cutoff is not in v2's labels.
    later = next(i for i in w["new"] if i not in rated)
    feed.record_rating(cfg, snap, later, "neutral", now=at(4))
    assert later not in {r["item_id"] for r in feed.next_labels(cfg, {"item": []}, at(3), w["ratings"])}

    # 4. v2 vs. v1 interleaved; window v2. Both versions score from their saved models: nothing is fitted.
    assert all(feed.model_path(d, v2["kind"], s).exists() for s in v2["seeds"])
    fits = []
    real_fit = feed.fit_one
    feed.fit_one = lambda *a: fits.append(a) or real_fit(*a)
    try:
        snap2 = feed.rebuild(cfg, now=at(5), inputs=inputs, ratings_path=w["ratings"], paths=paths, log=quiet)
    finally:
        feed.fit_one = real_fit
    assert fits == []
    assert all(snap2["scores"]["v1"][i] == snap["scores"]["v1"][i] for i in snap2["scores"]["v1"])
    assert snap2["live"] == ["v2", "v1"] and snap2["window"] == "v2"
    assert set(snap2["scores"]) == {"v1", "v2"}
    assert {r["slot"] for r in snap2["order"]} <= {"v1", "v2", "random"}
    assert len(snap2["order"]) == len(w["new"]) - len(rated) - 1

    # 5. A re-rating keeps the slot and window it was first rated in; results count the latest rating.
    before = len(feed.feedback_rows(cfg))
    first_at = next(r["rated_at"] for r in feed.feedback_rows(cfg) if r["item_id"] == rated[0])
    row = feed.record_rating(cfg, snap2, rated[0], "more_like_this", now=at(5, 13))
    assert row["window"] == "v1" and row["rerating"] and row["first_rated_at"] == first_at
    rows = feed.feedback_rows(cfg)
    assert len(rows) == before and [r["rating"] for r in rows if r["item_id"] == rated[0]] == ["more_like_this"]
    res = {(r["window"], r["slot"]): r for r in feed.window_results(cfg)}
    assert sum(r["rated"] for r in res.values()) == len(rated) + 1
    assert sum(r["liked"] for r in res.values()) == 3
    assert sum(r["shown"] for r in res.values()) == 4
    text = feed.report(cfg)
    assert "| v1 |" in text and "| v2 |" in text
    assert "newest vs. previous" not in text  # nothing shown in window v2 yet: no interleaving table
    # 6. Window v2: items shown and one of v2's picks liked; the interleaving table compares v2 with v1.
    page = [r for r in snap2["order"][:4] if r["slot"] != "random"]
    feed.log_shown(cfg, snap2, [r["item_id"] for r in page], now=at(5, 14))
    feed.record_rating(cfg, snap2, next(r["item_id"] for r in page if r["slot"] == "v2"), "more_like_this", now=at(5, 15))
    shown_v2 = Counter(r["slot"] for r in page)
    assert f"| v2 | v2 vs. v1 | {shown_v2['v2']} / {shown_v2['v1']} | 1 / 0 | v2 | 1.000 |" in feed.report(cfg)


def test_sign_test_and_interleaving_per_window():
    assert feed.sign_test(0, 0) == 1.0 and feed.sign_test(3, 3) == 1.0
    assert feed.sign_test(5, 0) == feed.sign_test(0, 5) == pytest.approx(2 / 32)
    assert feed.sign_test(20, 10) == pytest.approx(0.0987, abs=1e-4)  # the v2 window on Dec 12
    results = [{"window": "v1", "slot": "v1", "shown": 9, "liked": 3}, {"window": "v1", "slot": "random", "shown": 1, "liked": 1},
               {"window": "v2", "slot": "v1", "shown": 4, "liked": 1}, {"window": "v2", "slot": "v2", "shown": 4, "liked": 3},
               {"window": "v2", "slot": "random", "shown": 1, "liked": 1},
               {"window": "v3", "slot": "v2", "shown": 2, "liked": 1}, {"window": "v3", "slot": "v3", "shown": 2, "liked": 1}]
    duels = feed.interleaving(results)
    assert [(d["window"], d["previous"], d["shown"], d["liked"], d["winner"]) for d in duels] == \
        [("v2", "v1", (4, 4), (3, 1), "v2"), ("v3", "v2", (2, 2), (1, 1), "tie")]  # v1 alone: no comparison
    assert duels[0]["sign_test_p"] == pytest.approx(0.625)


def test_v2_needs_a_positive_validation_rating(tmp_path):
    w = world(tmp_path)
    ratings = [json.loads(l) for l in w["ratings"].read_text().splitlines()]
    for r in ratings:
        r["rating"] = "neutral"
    _write_jsonl(w["ratings"], ratings)
    with pytest.raises(SystemExit, match="no more_like_this"):
        feed.train_next(w["cfg"], now=at(3), inputs=w["inputs"], ratings_path=w["ratings"], log=lambda *a: None)


def test_context_line_uses_topics_similar_liked_items_and_shared_entities():
    cfg = feed.load_config(Path("config/feed.yml"))
    x = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.95, 0.05]], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ctx = {"topics": {"new": ["ai_research"]}, "x": x, "index": {"new": 0, "liked1": 1, "liked2": 2, "liked3": 3},
           "titles": {"liked1": "Liked one", "liked2": "Liked two", "liked3": "Liked three"},
           "entities": {"new": [("organization:openai", "OpenAI")]}, "liked_entity_counts": {"organization:openai": 2}}
    line = feed.context_line("new", ["liked1", "liked2", "liked3"], ctx, cfg)
    assert line == "Topics: ai research · Similar to an item you liked: “Liked three” · Mentions OpenAI (in 2 items you liked)"
    ctx["liked_entity_counts"] = {"organization:openai": 1}
    assert "Mentions" not in feed.context_line("new", ["liked2"], ctx, cfg) and "Similar" not in feed.context_line("new", ["liked2"], ctx, cfg)


def test_real_config_loads():
    cfg = feed.load_config(Path("config/feed.yml"))
    assert cfg["v1_model"] == "random_forest_emb_src_topics" and min(cfg["reader_weight"]) > 1


def test_page_renders_and_records_a_rating(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    w = world(tmp_path)
    cfg = w["cfg"]
    snap = feed.rebuild(cfg, now=at(2), inputs=w["inputs"], ratings_path=w["ratings"], paths=w["paths"], log=lambda *a: None)
    path = tmp_path / "feed.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))  # keep the button order
    monkeypatch.setenv("PNEWS_FEED_CONFIG", str(path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "feed.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 4 and [t.label for t in app.tabs] == ["Feed", "History", "Graph", "Versions"]
    # Each tab draws only while open: a rerun that re-sends a few hundred cards (History with 210
    # ratings) stalled the browser, and the Graph and Versions tabs stayed blank.
    assert app.tabs[0].children and not any(t.children for t in app.tabs[1:])
    assert not any("Refresh" in b.label or "Rebuild" in b.label for b in app.button)
    first = snap["order"][0]["item_id"]
    next(b for b in app.button if b.key == f"{first}_None_rate_more_like_this").click().run()
    assert not app.exception
    rows = feed.feedback_rows(cfg)
    assert [(r["item_id"], r["rating"], r["window"]) for r in rows] == [(first, "more_like_this", "v1")]
    shown = feed.read_jsonl(Path(cfg["shown_file"]))
    assert len(shown) == cfg["page_size"] + 1  # the next item moved up
    assert all(r["scores"] == {"v1": snap["scores"]["v1"][r["item_id"]]} for r in shown)
    # Open History (AppTest cannot click a tab; the tabs' key is "tab"): the rated item is there.
    app.session_state["tab"] = "History"
    app.run()
    assert not app.exception and not app.tabs[0].children
    assert any(b.key == f"{first}_more_like_this_rate_neutral" for b in app.button)
    # Re-rating in History replaces the row: one row per item, the last label counts.
    next(b for b in app.button if b.key == f"{first}_more_like_this_rate_show_less").click().run()
    assert not app.exception
    assert [(r["item_id"], r["rating"]) for r in feed.feedback_rows(cfg)] == [(first, "show_less")]
    # Buttons left to right: Show less, Neutral, More like this.
    assert [b.label for b in app.button if b.key and b.key.startswith(f"{first}_show_less_rate_")] == \
        ["Show less", "Neutral", "More like this"]
    # History shows a page at a time, newest first rating first; a re-rated item keeps its place.
    later = [r["item_id"] for r in snap["order"] if r["item_id"] != first][:cfg["page_size"]]
    for k, iid in enumerate(later):
        feed.record_rating(cfg, snap, iid, "neutral", now=datetime.now(timezone.utc) + timedelta(minutes=k + 1))
    history = lambda: [b.key[:16] for b in app.button if b.key and b.key.endswith("_rate_neutral")]
    app.run()
    assert history() == later[::-1]
    next(b for b in app.button if b.key == f"{later[0]}_neutral_rate_show_less").click().run()
    assert history() == later[::-1]
    next(b for b in app.button if b.key == "history_page_next").click().run()
    assert not app.exception and history() == [first]
    # The other tabs open too.
    app.session_state["tab"] = "Versions"
    app.run()
    assert not app.exception and app.tabs[3].children and not app.tabs[1].children


def test_page_read_only_writes_nothing(tmp_path, monkeypatch):
    """PNEWS_READ_ONLY=1 (run_all.py's dashboard): no rating, Fetch or Train buttons; the shown log is not written."""
    from streamlit.testing.v1 import AppTest

    w = world(tmp_path)
    cfg = w["cfg"]
    snap = feed.rebuild(cfg, now=at(2), inputs=w["inputs"], ratings_path=w["ratings"], paths=w["paths"], log=lambda *a: None)
    first = snap["order"][0]["item_id"]
    feed.record_rating(cfg, snap, first, "more_like_this", now=at(2, 13))
    path = tmp_path / "feed.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    monkeypatch.setenv("PNEWS_FEED_CONFIG", str(path))
    monkeypatch.setenv("PNEWS_READ_ONLY", "1")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "feed.py"), default_timeout=30).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Summary", "Feed", "History", "Graph", "Versions", "v1 vs. v2 models"]
    assert any("No window with two live versions yet" in m.value for m in app.tabs[0].markdown)  # this world has v1 only
    for tab in ("Feed", "History", "Graph", "Versions", "v1 vs. v2 models", "Summary"):
        app.session_state["tab"] = tab
        app.run()
        assert not app.exception
        assert not [b.key for b in app.button if b.key and "_rate_" in b.key]
        assert not any(b.label in ("Fetch updates", "Train a new version") for b in app.button)
        if tab == "History":
            assert any("The reader's rating: **More like this**" in c.value for c in app.caption)
        if tab == "v1 vs. v2 models":  # this world has v1 only
            assert any("No retrained version yet" in i.value for i in app.info)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def _graph_data(w, labels, reader_weight=None):
    hetero, nodes, _, _ = feed.build_feed_graph(w["cfg"], w["inputs"])
    return feed.make_data(hetero, nodes, labels, reader_weight)


@pytest.mark.parametrize("kind,params", [
    ("source_only", {"alpha": 1.0}), ("logreg", {"features": "emb", "C": 1.0}),
    ("random_forest", {"features": "emb_src_topics", "n_estimators": 20}),
    ("gcn", {"hidden": 16, "dropout": 0.0, "lr": 0.01, "epochs": 15, "patience": 30}),
    ("transformer", {"hidden": 16, "dropout": 0.0, "lr": 0.01, "epochs": 15, "patience": 30, "heads": 4})])
def test_saved_models_reproduce_their_fit_and_score_a_grown_graph(tmp_path, kind, params):
    w = world(tmp_path)
    labels = feed.v1_labels(w["cfg"])
    full = w["inputs"]
    old_only = {**full, "items": [i for i in full["items"] if i["first_seen_at"] < FREEZE]}
    small = _graph_data({**w, "inputs": old_only}, labels)  # the graph when the version was created
    grown = _graph_data(w, labels)                           # later: the new items added
    assert grown.n_items > small.n_items
    version = {"version": "vt", "kind": kind, "params": params, "seeds": [1]}
    scores, obj = feed.fit_one(version, small, 1)
    path = feed.model_path(tmp_path / "vt", kind, 1)
    feed.save_model(path, kind, obj)
    assert np.allclose(feed.predict_saved(version, feed.load_model(path, kind), small), scores, atol=1e-6)
    later = feed.predict_saved(version, feed.load_model(path, kind), grown)  # no training
    assert len(later) == grown.n_items and np.isfinite(later).all()
    if kind != "gcn" and kind != "transformer":  # flat models: old items keep their scores exactly
        old = [grown.item_ids.index(i) for i in small.item_ids]
        assert np.allclose(later[old], scores, atol=1e-6)


def test_v1_is_created_once_and_checked_against_saved_predictions(tmp_path):
    w = world(tmp_path)
    cfg = w["cfg"]
    hetero, nodes, _, _ = feed.build_feed_graph(cfg, w["inputs"])
    recipe = {"version": "v1", "kind": "logreg", "params": {"features": "emb", "C": 1.0}, "seeds": [1, 2]}
    data = feed.make_data(hetero, nodes, feed.v1_labels(cfg))
    truth = {s: feed.fit_one(recipe, data, s)[0] for s in recipe["seeds"]}
    val = [iid for iid, m in zip(data.item_ids, data.masks["validation"]) if m]
    rows = [{"model": "logreg_emb", "seed": s, "item_id": iid, "score": round(float(truth[s][data.item_ids.index(iid)]), 6)}
            for s in recipe["seeds"] for iid in val]
    rows[0]["score"] += 0.01
    _write_jsonl(Path(cfg["v1_predictions"]), rows)
    d = Path(cfg["versions_dir"]) / "v1"
    with pytest.raises(SystemExit, match="differs from results_v1"):
        feed.create_v1(cfg, hetero, nodes, log=lambda *a: None)
    assert not (d / "version.json").exists() and not feed.model_path(d, "logreg", 1).exists()  # nothing saved

    rows[0]["score"] -= 0.01
    _write_jsonl(Path(cfg["v1_predictions"]), rows)
    feed.create_v1(cfg, hetero, nodes, log=lambda *a: None)
    assert (d / "version.json").exists() and all(feed.model_path(d, "logreg", s).exists() for s in (1, 2))
    v1 = feed.load_version(d)
    assert np.allclose(feed.version_scores(v1, d, data), np.mean([truth[1], truth[2]], axis=0), atol=1e-6)

    feed.model_path(d, "logreg", 2).unlink()  # missing models are an error, never re-fitted
    with pytest.raises(SystemExit, match="no saved model for seeds \\[2\\]"):
        feed.version_scores(v1, d, data)


def test_rating_is_credited_to_the_slot_that_showed_the_item(tmp_path):
    w = world(tmp_path)
    cfg = w["cfg"]
    snap = feed.rebuild(cfg, now=at(2), inputs=w["inputs"], ratings_path=w["ratings"], paths=w["paths"], log=lambda *a: None)
    first = snap["order"][0]
    feed.log_shown(cfg, snap, [first["item_id"]], now=at(2))
    # A later fetch reshuffles the feed in the same window: the item now sits in another slot.
    moved = {**snap, "order": [{**r, "slot": "random" if r["slot"] != "random" else "v1", "position": 99}
                               if r["item_id"] == first["item_id"] else r for r in snap["order"]]}
    row = feed.record_rating(cfg, moved, first["item_id"], "more_like_this", now=at(3))
    assert (row["slot"], row["position"]) == (first["slot"], first["position"])
    res = {r["slot"]: r for r in feed.window_results(cfg)}
    assert res[first["slot"]]["shown"] == 1 and res[first["slot"]]["rated"] == 1


def test_graph_view_is_saved_with_the_feed_and_filtered(tmp_path):
    from pnews import feed_graph

    w = world(tmp_path)
    cfg = w["cfg"]
    snap = feed.rebuild(cfg, now=at(2), inputs=w["inputs"], ratings_path=w["ratings"], paths=w["paths"], log=lambda *a: None)
    view = feed_graph.load_view(cfg)
    assert view["built_at"] == snap["built_at"]
    assert feed.graph_view(cfg, snap) == view  # current: not laid out again
    rows = view["nodes"]
    items = [r for r in rows if r["type"] == "item"]
    assert {r["id"] for r in items if r["new"]} == set(w["new"])
    assert {r["type"] for r in rows} == {"item", "source", "topic", "entity"}

    rated = {w["new"][0]: "more_like_this", w["new"][1]: "show_less"}
    kept, edges = feed_graph.select(view, rated, min_entity_items=2, types=set(feed_graph.TYPES), similar=True)
    assert len(kept) == len(rows) - sum(r["type"] == "entity" and r["degree"] < 2 for r in rows)
    assert any(e[2] == "similar" for e in edges)
    kept, edges = feed_graph.select(view, rated, min_entity_items=2, types=set(feed_graph.TYPES), similar=False,
                                    items="rated")
    assert {rows[k]["id"] for k in kept if rows[k]["type"] == "item"} == set(rated)
    assert all(e[2] != "similar" for e in edges)
    assert all(rows[k]["type"] != "entity" or any(k in e[:2] for e in edges) for k in kept)  # no loose entities
    kept, edges = feed_graph.select(view, rated, min_entity_items=10**6, types={"item", "entity"}, similar=False)
    assert {rows[k]["type"] for k in kept} == {"item"} and not edges

    # A title cannot break out of the page's script; items take the reader's rating colour.
    view["nodes"][kept[0]]["label"] = "</script><script>alert(1)</script>"
    kept, edges = feed_graph.select(view, rated, min_entity_items=2, types=set(feed_graph.TYPES), similar=False)
    html = feed_graph.to_html(view, rated, kept, edges)
    assert "<script>alert(1)" not in html and "alert(1)" in html
    assert feed_graph.ITEM_COLORS["more_like_this"] in html and feed_graph.ITEM_COLORS["show_less"] in html
    assert html.count(feed_graph.FOCUS_SCRIPT) == 1 and html.index(feed_graph.FOCUS_SCRIPT) < html.index("</body>")


def test_graph_view_exports_to_gexf_as_the_tab_draws_it(tmp_path):
    import networkx as nx

    from pnews import feed_graph

    w = world(tmp_path)
    cfg = w["cfg"]
    feed.rebuild(cfg, now=at(2), inputs=w["inputs"], ratings_path=w["ratings"], paths=w["paths"], log=lambda *a: None)
    view = feed_graph.load_view(cfg)
    rated = {w["new"][0]: "more_like_this", w["new"][1]: "show_less"}
    out = tmp_path / "graph_feed.gexf"
    feed_graph.export_gexf(view, rated, out)

    g = nx.read_gexf(out)
    rows = view["nodes"]
    assert g.number_of_nodes() == len(rows) and g.number_of_edges() == len(view["edges"])  # no filters
    assert {a["relation"] for *_, a in g.edges(data=True)} == {e[2] for e in view["edges"]}
    for r in rows:
        a = g.nodes[f"{r['type']}:{r['id']}"]
        assert (a["node_type"], a["label"], a["degree"]) == (r["type"], r["label"], r["degree"])
        # The saved layout, scaled as in the tab, y flipped (Gephi's y axis points up).
        assert a["viz"]["position"]["x"] == pytest.approx(r["x"] * feed_graph.LAYOUT_SCALE)
        assert a["viz"]["position"]["y"] == pytest.approx(-r["y"] * feed_graph.LAYOUT_SCALE)
        if r["type"] == "item":
            status = feed_graph.item_status(r, rated)
            assert (a["rating"], a["status"], a["new"]) == (rated.get(r["id"], ""), status, r["new"])
            hex_color = feed_graph.ITEM_COLORS[status]
        else:
            assert a["rating"] == a["status"] == ""
            hex_color = feed_graph.NODE_COLORS[r["type"]]
        c = a["viz"]["color"]
        assert "#%02x%02x%02x" % (c["r"], c["g"], c["b"]) == hex_color
    assert sum(a["rating"] != "" for _, a in g.nodes(data=True)) == len(rated)


# ---------------------------------------------------------------- the dashboard's v1 vs. v2 models tab
def test_read_only_page_sets_v1_models_next_to_the_next_version(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    w = world(tmp_path)
    cfg, inputs, paths = w["cfg"], w["inputs"], w["paths"]
    quiet = lambda *a, **k: None
    snap = feed.rebuild(cfg, now=at(2), inputs=inputs, ratings_path=w["ratings"], paths=paths, log=quiet)
    for src in ("a", "b"):
        ids = sorted((i for i in w["new"] if w["items"][i]["source_id"] == src), key=lambda i: w["items"][i]["published_at"])[-3:]
        for n, iid in enumerate(ids):
            feed.record_rating(cfg, snap, iid, "more_like_this" if n == 2 else "show_less", now=at(2, 13))
    feed.train_next(cfg, now=at(3), inputs=inputs, ratings_path=w["ratings"], log=quiet)

    scores = {"pr_auc": [0.5, 0.0], "f1": [0.4, 0.0]}
    Path(cfg["results_v1"]).write_text(json.dumps({"models": {"logreg_emb": {
        "selected": {"C": 1.0}, "test": {"reader": scores, "persona": {"pr_auc": [0.7, 0.0], "f1": [0.6, 0.0]}}}}}))
    path = tmp_path / "feed.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    monkeypatch.setenv("PNEWS_FEED_CONFIG", str(path))
    monkeypatch.setenv("PNEWS_READ_ONLY", "1")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "feed.py"), default_timeout=30).run()
    assert not app.exception and app.tabs[-1].label == "v1 vs. v2 models"
    assert any("The two model families" in m.value for m in app.tabs[0].markdown)
    app.session_state["tab"] = "v1 vs. v2 models"
    app.run()
    table = " ".join(m.value for m in app.tabs[-1].markdown)
    assert not app.exception and "| logreg_emb | 0.500 ± 0.000 |" in table and "PR-AUC v2, reader" in table
