"""Offline tests for pnews.label (persona labels): the decision model is faked, no API calls."""

import json
from pathlib import Path

import pytest

from pnews import label

LABELS = ["more_like_this", "neutral", "show_less"]


def choice(c, probs=None, conf=None):
    a = {"type": "choice", "choice": c}
    if probs is not None:
        a["probabilities"] = probs
    if conf is not None:
        a["confidence"] = conf
    return a


def test_real_persona_and_question_load():
    cfg = label.load_config(Path("config/decisions.yml"))
    persona = label.load_persona(Path(cfg["labels"]["persona_file"]))
    assert "<!--" not in persona and "More like this" in persona
    q = label.load_question(Path(cfg["labels"]["prompt_file"]), persona)
    assert q["type"] == "choice" and list(q["criteria"]) == LABELS
    assert persona in q["instructions"] and "{persona}" not in q["instructions"]


def test_load_question_rejects_bad_files(tmp_path):
    f = tmp_path / "q.md"
    for body in ("no marker {persona}", "{persona}\n===CRITERIA===\nonly_one: x\n",
                 "{persona}\n===CRITERIA===\nBad Key: x\nother: y\n", "no persona\n===CRITERIA===\na: x\nb: y\n"):
        f.write_text(body)
        with pytest.raises(ValueError):
            label.load_question(f, "persona")


def test_parse_choice():
    probs = {"more_like_this": 0.7, "neutral": 0.2, "show_less": 0.1}
    assert label.parse_choice(choice("more_like_this", probs, 0.7), LABELS) == ("more_like_this", probs, 0.7)
    assert label.parse_choice(choice("neutral"), LABELS) == ("neutral", None, None)  # no probabilities given
    assert label.parse_choice(choice("neutral", {"neutral": 0.9}), LABELS)[1] == {"more_like_this": 0.0, "neutral": 0.9,
                                                                                 "show_less": 0.0}
    for bad in ({"type": "refusal"}, choice("maybe"), choice("neutral", {"other": 1.0}), choice("neutral", {"neutral": 2}),
                {"type": "noul", "noul": 0.5}, None):
        assert label.parse_choice(bad, LABELS) is None


def test_input_hash_changes_with_persona_and_model():
    q = {"type": "choice", "instructions": "persona A", "criteria": {"a": "x", "b": "y"}}
    h = label.input_hash("m", "v1", "p1", "state", q)
    assert h == label.input_hash("m", "v1", "p1", "state", dict(q))
    assert h != label.input_hash("m", "v1", "p1", "state", {**q, "instructions": "persona B"})
    assert h != label.input_hash("m2", "v1", "p1", "state", q)
    assert h != label.input_hash("m", "v1", "p2", "state", q)


def _files(tmp_path, sources=("src",), n=1):
    feeds = "".join(f'  - {{id: {s}, name: {s.upper()}, url: "https://{s}/f"}}\n' for s in sources)
    (tmp_path / "feeds.yml").write_text("feeds:\n" + feeds)
    items = [{"item_id": f"{s}{i}", "source_id": s, "title": f"T {s}{i}", "summary": "x", "url": f"https://{s}/{i}",
              "first_seen_at": "2026-11-01T00:00:00Z"} for s in sources for i in range(n)]
    (tmp_path / "split.yml").write_text('freeze_at: "2026-11-28T05:00:00Z"\n')
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (tmp_path / "content.jsonl").write_text("".join(
        json.dumps({"item_id": i["item_id"], "status": "ok", "text": "A new open-source model was released."}) + "\n"
        for i in items))
    return ["--feeds", str(tmp_path / "feeds.yml"), "--items", str(tmp_path / "items.jsonl"),
            "--content", str(tmp_path / "content.jsonl"), "--cache", str(tmp_path / "cache.jsonl"),
            "--out", str(tmp_path / "labels.jsonl"), "--env-file", str(tmp_path / "none.env"),
            "--split-config", str(tmp_path / "split.yml")]


def test_run_caches_and_reuses(tmp_path, monkeypatch):
    argv = _files(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    sent = []

    def fake(cfg, model, state, questions, api_key, limiter):
        sent.append(questions)
        return {"answers": {"rating": choice("more_like_this", {"more_like_this": 0.8, "neutral": 0.15,
                                                                "show_less": 0.05}, 0.8)},
                "model": model, "provider": "fake", "usage": {"cost": 0.0001}}

    monkeypatch.setattr(label, "call_decisions", fake)
    label.main(argv)
    label.main(argv)
    assert len(sent) == 1 and list(sent[0]) == ["rating"]
    assert "More like this" in sent[0]["rating"]["instructions"]  # the persona is in the question
    row = json.loads((tmp_path / "labels.jsonl").read_text())
    assert row["label"] == "more_like_this" and row["probs"]["neutral"] == 0.15
    lcfg = label.load_config(Path("config/decisions.yml"))["labels"]
    assert (row["model"], row["persona_version"]) == (lcfg["model"], lcfg["persona_version"])


def test_refused_answer_is_not_cached(tmp_path, monkeypatch):
    argv = _files(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(label, "call_decisions", lambda *a, **k: {"answers": {"rating": {"type": "refusal"}},
                                                                   "model": "m", "provider": "p", "usage": None})
    label.main(argv)
    assert not (tmp_path / "cache.jsonl").exists()


def test_per_source_dry_run(tmp_path, capsys):
    argv = _files(tmp_path, sources=("a", "b"), n=3)
    label.main(argv + ["--per-source", "2", "--dry-run"])
    assert "4 items selected" in capsys.readouterr().out


def test_items_after_the_freeze_are_not_labelled(tmp_path, monkeypatch, capsys):
    argv = _files(tmp_path, n=2)
    items = [json.loads(l) for l in (tmp_path / "items.jsonl").read_text().splitlines()]
    items[1]["first_seen_at"] = "2026-12-05T21:43:00Z"
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    sent = []
    monkeypatch.setattr(label, "call_decisions", lambda cfg, model, state, *a: sent.append(state) or {
        "answers": {"rating": choice("neutral")}, "model": model, "provider": "fake", "usage": None})
    label.main(argv)
    out = capsys.readouterr().out
    assert "1 items collected after the freeze" in out and "1 items selected" in out
    assert len(sent) == 1
    rows = [json.loads(l) for l in (tmp_path / "labels.jsonl").read_text().splitlines()]
    assert [r["item_id"] for r in rows] == [items[0]["item_id"]]
