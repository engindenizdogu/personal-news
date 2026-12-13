"""Offline tests for pnews.audit (entity validation). spaCy is faked where a model would be needed."""

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from pnews import audit

CFG = audit.load_config(Path("config/audit.yml"))


def ent(name, etype, mention=None):
    from pnews.enrich import entity_key

    return {"entity_id": entity_key(etype, name, {})[0], "name": name, "type": etype, "mention": mention or name}


def row(item_id, source, ents, words=100):
    return {"item_id": item_id, "source_id": source, "status": "ok", "entities": ents, "text_source": "article",
            "input_words": words, "prompt_version": "entities_v1"}


class FakeNLP:
    """Stands in for spaCy: finds fixed (text, label) pairs in each document."""

    def __init__(self, spans):
        self.spans = spans

    def pipe(self, texts, batch_size=32):
        for t in texts:
            yield SimpleNamespace(ents=[SimpleNamespace(text=s, label_=l) for s, l in self.spans if s in t])


# ---------------------------------------------------------------- sample


def test_draw_sample_is_seeded_and_spreads_over_sources():
    cands = [row(f"{s}{i}", s, []) for s in "abc" for i in range(5)]
    first = audit.draw_sample(cands, 4, seed=1)
    assert first == audit.draw_sample(list(reversed(cands)), 4, seed=1)  # input order does not matter
    assert {r["source_id"] for r in first[:3]} == {"a", "b", "c"}  # every source before any repeats
    assert len(audit.draw_sample(cands, 100, seed=1)) == 15


def test_context_marks_the_mention():
    c = audit.context("Title", "Sam Altman said OpenAI will ship.", "openai", width=8)
    assert "[OpenAI]" in c and c.startswith("…")
    assert "not found" in audit.context("T", "text", "Gemini")


# ---------------------------------------------------------------- spaCy agreement and scoring


def test_spacy_entities_maps_types_and_dedupes():
    nlp = FakeNLP([("OpenAI", "ORG"), ("the U.S.", "GPE"), ("Monday", "DATE")])
    [ents] = audit.spacy_entities(nlp, ["OpenAI and OpenAI in the U.S. on Monday"], CFG["spacy_types"])
    assert [(e["key"], e["type"]) for e in ents] == [("openai", "organization"), ("us", "location")]


def test_agreement_matches_on_mention_or_name():
    llm = [ent("United States", "location", "U.S."), ent("Stripe", "organization")]
    sp = [{"text": "U.S.", "label": "GPE", "type": "location", "key": "us"},
          {"text": "Altman", "label": "PERSON", "type": "person", "key": "altman"}]
    llm_side, sp_side = audit.agreement(llm, sp)
    assert [m is not None for _, m in llm_side] == [True, False]
    assert [found for _, found in sp_side] == [True, False]


def test_gold_and_spacy_score():
    ws = [{"verdict": "ok", "name": "OpenAI", "mention": "OpenAI", "type": "organization", "correct_value": ""},
          {"verdict": "not_entity", "name": "Cloud", "mention": "cloud", "type": "product", "correct_value": ""},
          {"verdict": "wrong_type", "name": "Paris", "mention": "Paris", "type": "person", "correct_value": "location"}]
    gold = audit.gold_entities(ws, [{"name": "Sam Altman", "mention": "Altman", "type": "person"}])
    assert len(gold) == 3 and gold[1]["type"] == "location"
    sp = [{"key": "openai", "type": "organization"}, {"key": "altman", "type": "person"},
          {"key": "paris", "type": "organization"}, {"key": "monday club", "type": "organization"}]
    assert audit.score_spacy(sp, gold) == (3, 3, 2)  # 3 matched, Paris has the wrong type


def test_check_annotations_rejects_bad_rows():
    good = {"row": "1", "verdict": "ok", "correct_value": ""}
    with pytest.raises(SystemExit):
        audit.check_annotations([{**good, "verdict": "maybe"}], [], set(), False)
    with pytest.raises(SystemExit):
        audit.check_annotations([{**good, "verdict": "wrong_type", "correct_value": "company"}], [], set(), False)
    with pytest.raises(SystemExit):
        audit.check_annotations([{**good, "verdict": ""}], [], set(), False)  # unmarked
    assert audit.check_annotations([good, {**good, "verdict": ""}], [], set(), True) == [good]
    with pytest.raises(SystemExit):  # missed entity for an item that is not a recall item
        audit.check_annotations([good], [{"item_id": "x", "name": "A", "type": "person"}], {"y"}, False)


# ---------------------------------------------------------------- rules and apply


RULE_ROWS = [
    row("1", "a", [ent("OpenAI", "organization"), ent("GPT-4", "product"), ent("Sam Altman", "person")]),
    row("2", "a", [ent("OpenAI", "organization"), ent("GPT-5", "product"), ent("Altman", "person")]),
    row("3", "b", [ent("OpenAI", "product"), ent("Open AI", "organization")]),
    row("4", "b", [ent("Nobody", "person")]),
]


def test_find_issues():
    issues = audit.find_issues(RULE_ROWS, 0.92, top=1)
    kinds = [(i["kind"], i["entity"], i["other"]) for i in issues]
    assert ("type_conflict", "OpenAI", "") in kinds
    assert issues[0]["suggestion"].startswith("type:organization")
    assert ("near_duplicate", "OpenAI", "Open AI") in kinds
    assert ("near_duplicate", "Sam Altman", "Altman") in kinds  # full name kept for people
    assert not any("GPT" in i["entity"] for i in issues if i["kind"] == "near_duplicate")  # versions differ
    assert [i["entity"] for i in issues if i["kind"] == "high_degree"] == ["OpenAI"]


def test_decisions_rekey_and_stats():
    issues = audit.find_issues(RULE_ROWS, 0.92, top=1)
    for i in issues:
        i["action"] = {"type_conflict": "type", "near_duplicate": "merge", "high_degree": "keep"}[i["kind"]]
    merge, types = audit.decisions([{k: str(v) for k, v in i.items()} for i in issues])
    assert merge == {"OpenAI": ["Open AI"], "Sam Altman": ["Altman"]} and types == {"OpenAI": "organization"}
    from pnews.enrich import _basic_norm

    aliases = {_basic_norm(a): c for c, al in merge.items() for a in [c, *al]}
    after = audit.rekey(RULE_ROWS, aliases, {_basic_norm(k): v for k, v in types.items()})
    assert [e["entity_id"] for e in after[2]["entities"]] == ["organization:openai"]  # merged and deduped
    before_s, after_s = audit.graph_stats(RULE_ROWS), audit.graph_stats(after)
    assert before_s["isolated_items"] == 2 and after_s["isolated_items"] == 1  # item 3 now shares OpenAI
    assert after_s["distinct_entities"] < before_s["distinct_entities"]
    with pytest.raises(SystemExit):
        audit.decisions([{"id": "1", "kind": "high_degree", "action": "merge", "suggestion": ""}])


def test_merge_into_another_entity_with_a_type():
    """merge:<name>[:<type>] on any row: the row's entity becomes an alias of <name> (case as written),
    and the type makes mentions the model typed differently one entity."""
    review = [{"id": "1", "kind": "type_conflict", "entity": "Calif", "action": "merge:California:Location", "suggestion": ""},
              {"id": "2", "kind": "type_conflict", "entity": "Microsoft Azure", "action": "merge:Azure:product", "suggestion": ""},
              {"id": "3", "kind": "high_degree", "entity": "Golden State", "action": "merge:California", "suggestion": ""}]
    merge, types = audit.decisions(review)
    assert merge == {"California": ["Calif", "Golden State"], "Azure": ["Microsoft Azure"]}
    assert types == {"California": "location", "Azure": "product"}
    from pnews.enrich import _basic_norm

    rows = [row("i1", "a", [ent("Calif", "organization")]), row("i2", "a", [ent("California", "location")]),
            row("i3", "a", [ent("Microsoft Azure", "organization"), ent("Azure", "product")])]
    aliases = {_basic_norm(a): c for c, al in merge.items() for a in [c, *al]}
    after = audit.rekey(rows, aliases, {_basic_norm(k): v for k, v in types.items()})
    assert [[e["entity_id"] for e in r["entities"]] for r in after] == [["location:california"], ["location:california"],
                                                                        ["product:azure"]]
    for bad in ("merge:", "merge:X:planet", "merge:X:location:extra"):
        with pytest.raises(SystemExit):
            audit.decisions([{"id": "9", "kind": "high_degree", "entity": "Y", "action": bad, "suggestion": ""}])
    with pytest.raises(SystemExit):  # two rows giving the same entity different types
        audit.decisions([review[0], {**review[2], "action": "merge:California:organization"}])


# ---------------------------------------------------------------- end to end


def _setup(tmp_path, rows):
    (tmp_path / "entities.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "entities_fixed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))  # steps 3-4 read it
    items = [{"item_id": r["item_id"], "source_id": r["source_id"], "title": f"Title {r['item_id']}", "summary": "",
              "first_seen_at": r.get("first_seen_at", "2026-11-20T00:00:00Z")} for r in rows]
    (tmp_path / "split.yml").write_text('freeze_at: "2026-11-27T00:00:00Z"\n')
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    text = "OpenAI and Sam Altman met Stripe in Paris."
    texts = {r["item_id"]: f"{text}\n" + ", ".join(e["mention"] for e in r["entities"]) + f" ({r['item_id']})." for r in rows}
    content = {i: {"item_id": i, "text": t} for i, t in texts.items()}
    (tmp_path / "content.jsonl").write_text("".join(json.dumps(c) + "\n" for c in content.values()))
    # pnews.enrich's inputs for apply: feeds, settings (rule off) and a cache answering each item with its entities.
    from pnews import enrich

    srcs = sorted({r["source_id"] for r in rows})
    (tmp_path / "feeds.yml").write_text("feeds:\n" + "".join(f'  - {{id: {s}, name: {s.upper()}, url: "https://{s}/f"}}\n' for s in srcs))
    cfg_text = re.sub(r"(?m)^boilerplate_min_items:.*$", "boilerplate_min_items: null", Path("config/enrich.yml").read_text())
    (tmp_path / "enrich.yml").write_text(cfg_text)
    ecfg = enrich.load_config(tmp_path / "enrich.yml")
    by_id = {r["item_id"]: r for r in rows}
    jobs = enrich.make_jobs(ecfg, items, content, {s: {"id": s, "name": s.upper()} for s in srcs})
    (tmp_path / "cache.jsonl").write_text("".join(json.dumps({
        "input_hash": h, "item_id": item["item_id"], "model": ecfg["model"], "prompt_version": ecfg["prompt_version"],
        "attempts": [{"content": json.dumps({"entities": [{k: e[k] for k in ("name", "type", "mention")}
                                                          for e in by_id[item["item_id"]]["entities"]]})}]}) + "\n"
        for item, _, _, h, _ in jobs))
    return ["--entities", str(tmp_path / "entities.jsonl"), "--items", str(tmp_path / "items.jsonl"),
            "--content", str(tmp_path / "content.jsonl"), "--out-dir", str(tmp_path / "audit"),
            "--tables", str(tmp_path / "tables"), "--fixes", str(tmp_path / "fixes.yml"),
            "--split-config", str(tmp_path / "split.yml"), "--feeds", str(tmp_path / "feeds.yml"),
            "--cache", str(tmp_path / "cache.jsonl"), "--enrich-config", str(tmp_path / "enrich.yml")]


def test_sample_then_score(tmp_path, monkeypatch, capsys):
    rows = [row(f"i{n}", s, [ent("OpenAI", "organization"), ent("Paris", "person")]) for n, s in enumerate("abcd")]
    argv = _setup(tmp_path, rows)
    audit.main(["sample", *argv])
    with pytest.raises(SystemExit):
        audit.main(["sample", *argv])  # never overwrites annotations without --force
    out = tmp_path / "audit"
    ws = audit.read_csv(out / "entity_worksheet.csv")
    assert len(ws) == 8 and "[OpenAI]" in ws[0]["context"]
    recall = json.loads((out / "sample.json").read_text())["recall_items"]
    for r in ws:
        r["verdict"], r["correct_value"] = ("ok", "") if r["name"] == "OpenAI" else ("wrong_type", "location")
    audit.write_csv(out / "entity_worksheet.csv", audit.WORKSHEET_FIELDS, ws)
    audit.write_csv(out / "missed_entities.csv", audit.MISSED_FIELDS,
                    [{"item_id": recall[0], "name": "Sam Altman", "type": "person", "mention": "Sam Altman", "note": ""}])
    monkeypatch.setattr(audit, "load_nlp", lambda m: FakeNLP([("OpenAI", "ORG"), ("Stripe", "ORG")]))
    audit.main(["score", *argv])
    table = (tmp_path / "tables" / "entity_validation.md").read_text()
    assert "| all | 8 | 100.0% | 50.0% | 50.0% |" in table
    assert "| spaCy |" in table and "| LLM |" in table


def test_rules_then_apply(tmp_path):
    argv = _setup(tmp_path, RULE_ROWS)
    audit.main(["rules", *argv])
    review_path = tmp_path / "audit" / "entity_review.csv"
    review = audit.read_csv(review_path)
    for r in review:
        r["action"] = "merge" if r["kind"] == "near_duplicate" else "keep"
    audit.write_csv(review_path, audit.REVIEW_FIELDS, review)
    audit.main(["apply", *argv])
    fixes = (tmp_path / "fixes.yml").read_text()
    assert "Open AI" in fixes and "Altman" in fixes
    table = (tmp_path / "tables" / "entity_rules.md").read_text()
    assert "| distinct entities | 8 | 8 | 6 |" in table  # raw, rule off, after merging Open AI and Altman
    audit.main(["apply", *argv])  # a rerun (fixes file now exists) gives the same table
    assert (tmp_path / "tables" / "entity_rules.md").read_text() == table


def test_rules_read_the_feeds_entities_not_v1s(tmp_path):
    argv = _setup(tmp_path, RULE_ROWS)
    (tmp_path / "entities_fixed.jsonl").write_text(json.dumps(row("x", "a", [ent("Solo", "product")])) + "\n")
    audit.main(["rules", *argv])
    review = audit.read_csv(tmp_path / "audit" / "entity_review.csv")
    assert {r["entity"] for r in review} == {"Solo"}  # only the high-degree row of the fixed file
    assert "feed's entities" in (tmp_path / "tables" / "entity_rules.md").read_text()


def test_boilerplate_report_counts_drops_and_names_the_lines():
    from pnews import enrich

    cfg = enrich.load_config(Path("config/enrich.yml"))
    feeds = {"s": {"id": "s", "name": "S"}, "t": {"id": "t", "name": "T"}}
    items = [{"item_id": f"s{k}", "source_id": "s", "title": f"Story {k}", "summary": ""} for k in range(3)]
    items.append({"item_id": "t0", "source_id": "t", "title": "Other", "summary": ""})
    content = {f"s{k}": {"item_id": f"s{k}", "text": f"Stripe on story {k}.\nRecent: Ladybird alpha"} for k in range(3)}
    content["t0"] = {"item_id": "t0", "text": "Recent: Ladybird alpha"}  # another source: does not count for s
    jobs = enrich.make_jobs(cfg, items, content, feeds)
    reply = json.dumps({"entities": [{"name": "Stripe", "type": "organization", "mention": "Stripe"},
                                     {"name": "Ladybird", "type": "product", "mention": "Ladybird"}]})
    cache = {h: {"input_hash": h, "model": "m", "prompt_version": "p", "attempts": [{"content": reply}]}
             for _, _, _, h, _ in jobs}
    table, rows = audit.boilerplate_report(jobs, cache, {}, [2, 4], cfg["max_input_words"])
    assert "| mentions dropped as boilerplate | 0 | 3 | 0 |" in table
    assert "| s | 3 | 3 | 0 |" in table and "| t |" not in table
    assert rows == [{"source_id": "s", "line_items": 3, "mentions_dropped": 3, "entities": "Ladybird 3",
                     "line": "Recent: Ladybird alpha"}]


def test_worksheet_caps_entities_except_on_recall_items(tmp_path):
    many = [ent(f"Org {c}", "organization") for c in "ABCDEFGHIJKL"]
    rows = [row("short", "a", many, words=100), row("long", "b", many, words=5000)]
    argv = _setup(tmp_path, rows)
    audit.main(["sample", *argv])
    ws = audit.read_csv(tmp_path / "audit" / "entity_worksheet.csv")
    per_item = {i: [r["name"] for r in ws if r["item_id"] == i] for i in ("short", "long")}
    assert len(per_item["short"]) == 12  # recall item: all entities
    assert len(per_item["long"]) == CFG["entities_per_item"]
    assert per_item["long"] == sorted(per_item["long"])  # original order kept
    assert audit.pick_entities(many, 8, 626, "long") == audit.pick_entities(many, 8, 626, "long")  # seeded
    assert audit.pick_entities(many, 8, 626, "long") != audit.pick_entities(many, 8, 626, "other")


def test_sample_uses_only_v1s_items(tmp_path):
    rows = [row("old", "a", [ent("OpenAI", "organization")]),
            {**row("new", "b", [ent("Stripe", "organization")]), "first_seen_at": "2026-12-06T00:00:00Z"}]
    argv = _setup(tmp_path, rows)
    audit.main(["sample", *argv])
    assert {r["item_id"] for r in audit.read_csv(tmp_path / "audit" / "entity_worksheet.csv")} == {"old"}
    assert json.loads((tmp_path / "audit" / "sample.json").read_text())["candidates"] == 1


def test_select_for_review_keeps_the_biggest_fixes_and_all_hubs():
    issues = audit.find_issues(RULE_ROWS, 0.92, top=1)
    kept, info = audit.select_for_review(issues, top=1)
    fixes = [i for i in kept if i["kind"] != "high_degree"]
    best = max(i["affected_items"] for i in issues if i["kind"] != "high_degree")
    assert len(fixes) == 1 and fixes[0]["affected_items"] == best
    assert [i["kind"] for i in kept][-1] == "high_degree" and [i["id"] for i in kept] == list(range(1, len(kept) + 1))
    assert info["kept"] == 1 and info["candidates"] == len(issues) - 1
