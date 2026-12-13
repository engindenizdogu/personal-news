"""Offline tests for pnews.topics and pnews.decisions: the decision model is faked, no API calls."""

import json
from pathlib import Path

import pytest

from pnews import decisions, topics

TOPICS = {"version": "topics_test", "status": "draft",
          "topics": [{"id": "ai_products", "desc": "AI launches"}, {"id": "fintech_payments", "desc": "Payments"},
                     {"id": "history", "desc": "History"}, {"id": "law_justice", "desc": "Courts"}]}
ITEM = {"item_id": "i1", "source_id": "src", "title": "Stripe adds AI checkout", "summary": "Short."}


def noul(p):
    return {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}


def _row(answers):
    return {"input_hash": "h", "model": "m", "prompt_version": "q1", "topics_version": "topics_test",
            "response": {"answers": answers}}


def _inp():
    return {"title": "t", "text": "x", "text_source": "article", "input_words": 1, "truncated": False}


# ---------------------------------------------------------------- config and prompt files


def test_real_config_topics_and_question_load():
    cfg = topics.load_config(Path("config/decisions.yml"))
    tl = topics.load_topics(Path(cfg["topics"]["topics_file"]))
    q = topics.build_questions(topics.load_question(Path(cfg["topics"]["prompt_file"])), tl["topics"])
    assert list(q) == [t["id"] for t in tl["topics"]]
    first = tl["topics"][0]
    assert q[first["id"]]["type"] == "noul" and first["desc"] in q[first["id"]]["instructions"]
    assert "{desc}" not in q[first["id"]]["instructions"] and "<!--" not in q[first["id"]]["instructions"]


def test_load_topics_rejects_bad_lists(tmp_path):
    f = tmp_path / "t.yml"
    for body in ("version: v\ntopics:\n  - {id: AI Research, desc: d}\n",
                 "version: v\ntopics:\n  - {id: a, desc: d}\n  - {id: a, desc: d}\n",
                 "version: v\ntopics:\n  - {id: a}\n",
                 "topics:\n  - {id: a, desc: d}\n"):
        f.write_text(body)
        with pytest.raises(ValueError):
            topics.load_topics(f)


# ---------------------------------------------------------------- selection rule


def test_select_topics_threshold_cap_and_minimum_one():
    probs = {"a": 0.9, "b": 0.7, "c": 0.6, "d": 0.55, "e": 0.1}
    assert topics.select_topics(probs, 0.5, 3) == (["a", "b", "c"], False)  # at most 3, highest first
    assert topics.select_topics({"a": 0.2, "b": 0.4}, 0.5, 3) == (["b"], True)  # none above: top one
    assert topics.select_topics({"a": 0.5}, 0.5, 3) == (["a"], False)  # threshold is inclusive
    assert topics.select_topics({"b": 0.6, "a": 0.6}, 0.5, 1) == (["a"], False)  # ties by id
    assert topics.select_topics({}, 0.5, 3) == ([], False)


def test_derive_output_refusals_missing_and_unexpected_keys():
    answers = {"ai_products": noul(0.8), "fintech_payments": noul(0.65), "history": {"type": "refusal"},
               "bogus": noul(0.99)}  # law_justice missing; bogus is not a topic
    out = topics.derive_output(ITEM, _inp(), _row(answers), TOPICS, 0.5, 3)
    assert out["status"] == "partial"
    assert out["topics"] == ["ai_products", "fintech_payments"]
    assert out["refused"] == ["history"] and out["missing"] == ["law_justice"] and out["unexpected"] == ["bogus"]
    assert "bogus" not in out["probs"] and "history" not in out["probs"]  # refusal is not "no"


def test_derive_output_all_refused_is_fallback():
    out = topics.derive_output(ITEM, _inp(), _row({t["id"]: {"type": "refusal"} for t in TOPICS["topics"]}), TOPICS, 0.5, 3)
    assert out["status"] == "fallback" and out["topics"] == []


def test_noul_probability_rejects_malformed():
    assert decisions.noul_probability(noul(0.3)) == 0.3
    for bad in ({"type": "refusal"}, {"type": "noul", "noul": 1.5}, {"type": "noul", "noul": "0.3"},
                {"type": "noul", "noul": True}, {"type": "choice", "choice": "a"}, None):
        assert decisions.noul_probability(bad) is None


def test_input_hash_changes_with_questions_and_model():
    q = topics.build_questions("Is it {desc}?", TOPICS["topics"])
    h = topics.input_hash("m", "q1", "state", q)
    assert h == topics.input_hash("m", "q1", "state", dict(q))
    assert h != topics.input_hash("m2", "q1", "state", q)
    edited = topics.build_questions("Is it {desc}?", [{**TOPICS["topics"][0], "desc": "changed"}, *TOPICS["topics"][1:]])
    assert h != topics.input_hash("m", "q1", "state", edited)  # editing a description changes the key


# ---------------------------------------------------------------- API client


def test_call_decisions_payload_and_response(monkeypatch):
    sent = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"model": "m", "provider": "p", "usage": {"cost": 0.0001},
                               "answers": {"a": noul(0.7)}}).encode()

    def fake_urlopen(req, timeout=None):
        sent["url"] = req.full_url
        sent["body"] = json.loads(req.data)
        return Resp()

    monkeypatch.setattr(decisions.urllib.request, "urlopen", fake_urlopen)
    cfg = {"api_url": "https://openrouter.ai/api/alpha/decisions"}
    q = {"a": {"type": "noul", "instructions": "?"}}
    out = decisions.call_decisions(cfg, "typesafe/jev-1.14", "article", q, "key", decisions.RateLimiter(0))
    assert sent["url"].endswith("/api/alpha/decisions")
    assert sent["body"] == {"model": "typesafe/jev-1.14", "state": "article", "questions": q}
    assert out["answers"]["a"]["noul"] == 0.7 and out["usage"]["cost"] == 0.0001


# ---------------------------------------------------------------- end to end with cache


def _files(tmp_path, n_per_source=1, sources=("src",)):
    feeds = "".join(f'  - {{id: {s}, name: {s.upper()}, url: "https://{s}/f"}}\n' for s in sources)
    (tmp_path / "feeds.yml").write_text("feeds:\n" + feeds)
    items = [{"item_id": f"{s}{n}", "source_id": s, "title": f"T {s}{n}", "summary": "x", "url": f"https://{s}/{n}"}
             for s in sources for n in range(n_per_source)]
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (tmp_path / "content.jsonl").write_text(
        "".join(json.dumps({"item_id": i["item_id"], "status": "ok", "text": "Stripe launched an AI checkout."}) + "\n"
                for i in items))
    return ["--feeds", str(tmp_path / "feeds.yml"), "--items", str(tmp_path / "items.jsonl"),
            "--content", str(tmp_path / "content.jsonl"), "--cache", str(tmp_path / "cache.jsonl"),
            "--out", str(tmp_path / "topics.jsonl"), "--env-file", str(tmp_path / "none.env")]


def test_run_uses_cache_on_second_run(tmp_path, monkeypatch):
    argv = _files(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    calls = []

    def fake_call(cfg, model, state, questions, api_key, limiter):
        calls.append(questions)
        answers = {k: noul(0.1) for k in questions}
        answers["fintech_payments"] = noul(0.9)
        answers["ai_products"] = noul(0.6)
        return {"answers": answers, "model": model, "provider": "fake", "usage": {"cost": 0.0002}}

    monkeypatch.setattr(topics, "call_decisions", fake_call)
    topics.main(argv)
    topics.main(argv)  # second run: everything cached
    assert len(calls) == 1 and len(calls[0]) == len(topics.load_topics(Path("config/topics.yml"))["topics"])
    row = json.loads((tmp_path / "topics.jsonl").read_text().splitlines()[0])
    assert row["topics"] == ["fintech_payments", "ai_products"] and row["status"] == "ok"
    assert row["model"] == "typesafe/jev-1.14" and row["prompt_version"] == "topic_question_v1"


def test_per_source_dry_run(tmp_path, capsys):
    argv = _files(tmp_path, n_per_source=3, sources=("a", "b"))
    topics.main(argv + ["--per-source", "2", "--dry-run"])
    assert "4 items selected" in capsys.readouterr().out


# ---------------------------------------------------------------- review fixes (Nov 27)


class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def _no_sleep_limiter():
    return decisions.RateLimiter(0, sleep=lambda s: None)


def test_call_decisions_retries_garbled_body_then_succeeds(monkeypatch):
    bodies = iter([b"<html>Bad gateway</html>", json.dumps({"answers": {"a": noul(0.4)}}).encode()])
    monkeypatch.setattr(decisions.urllib.request, "urlopen", lambda req, timeout=None: _Resp(next(bodies)))
    out = decisions.call_decisions({"api_url": "https://x"}, "m", "s", {}, "k", _no_sleep_limiter())
    assert out["answers"]["a"]["noul"] == 0.4


def test_call_decisions_garbled_body_gives_api_error_not_crash(monkeypatch):
    monkeypatch.setattr(decisions.urllib.request, "urlopen", lambda req, timeout=None: _Resp(b"<html>"))
    with pytest.raises(decisions.ApiError, match="unreadable response"):
        decisions.call_decisions({"api_url": "https://x", "max_rate_limit_retries": 1}, "m", "s", {}, "k",
                                 _no_sleep_limiter())


def test_call_decisions_retries_504(monkeypatch):
    import io
    import urllib.error

    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://x", 504, "Gateway Timeout", {}, io.BytesIO(b""))
        return _Resp(json.dumps({"answers": {}}).encode())

    monkeypatch.setattr(decisions.urllib.request, "urlopen", fake)
    decisions.call_decisions({"api_url": "https://x"}, "m", "s", {}, "k", _no_sleep_limiter())
    assert len(calls) == 2


def test_all_refused_response_is_not_cached(tmp_path, monkeypatch):
    argv = _files(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    calls = []

    def refuse_all(cfg, model, state, questions, api_key, limiter):
        calls.append(1)
        return {"answers": {k: {"type": "refusal"} for k in questions}, "model": model, "provider": "fake", "usage": None}

    monkeypatch.setattr(topics, "call_decisions", refuse_all)
    topics.main(argv)
    topics.main(argv)  # asked again: nothing was cached
    assert len(calls) == 2 and not (tmp_path / "cache.jsonl").exists()
