"""Entity validation: expert check, spaCy reference, rule checks (midterm feedback).

The midterm pipeline only *verified* entities (schema, mention found in the text, aliases).
This module *validates* them, in three steps (see PROJECT_PLAN.md):

1. Expert check of a seeded sample (`sample`, then the author fills in the worksheet, then `score`):
   precision, type accuracy, and recall on short items; spaCy scored on the same items. The
   worksheet holds up to `entities_per_item` random entities per item (seeded); recall items keep
   all of theirs, since recall needs every extracted entity judged.
2. spaCy NER as an independent reference over all items (`spacy`): how often the two agree.
3. Rule checks over all items (`rules`): one entity under several types, near-duplicate names,
   entities in the most items. The review file keeps the `review_top` fix candidates that change
   the most items, plus the high-degree list. The author approves fixes in it; `apply` writes
   them to config/entity_fixes.yml, which pnews.enrich applies when it rebuilds its output
   from the cache (no API calls). Reports entity and isolated-item counts before and after.
4. Boilerplate (`boilerplate`): lines repeated across many items of one source (a site banner,
   a "Recent articles" list) carry mentions that pass the grounding check. For each threshold in
   `boilerplate_thresholds`, the entities and links the rule would remove, per source, and the
   lines that cause the drops, for the author to spot-check; the author then sets
   `boilerplate_min_items` in config/enrich.yml.

Steps 1-2 read v1's entities (data/enrichment/entities.jsonl, never changed by steps 3-4), only
on v1's items (collected up to freeze_at in config/split.yml; the file also holds the feed's newer items).
Steps 3-4 work on the feed's entities (data/enrichment/entities_fixed.jsonl, all items, v2 on;
decided with the author Dec 12), which pnews.enrich writes with the boilerplate rule and the fixes.

Usage (after the full `pnews.enrich` run):
    uv run python -m pnews.audit sample     # data/audit/: worksheet, articles.md, missed_entities.csv
    uv run python -m pnews.audit score      # after filling in the worksheet
    uv run python -m pnews.audit spacy      # spaCy over all items; agreement table
    uv run python -m pnews.audit boilerplate  # what each threshold drops; set boilerplate_min_items
    uv run python -m pnews.enrich --limit 0   # rebuild the feed's entities with the rule (cached, free)
    uv run python -m pnews.audit rules      # data/audit/entity_review.csv for the author
    uv run python -m pnews.audit apply      # approved rows -> config/entity_fixes.yml
    uv run python -m pnews.enrich --limit 0 # rebuild the feed's entities with the fixes (cached, free)

Files the author fills in (worksheet, missed entities, review) are never overwritten unless
--force is given.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from pnews import enrich
from pnews.collect import load_feeds
from pnews.content import load_content, load_items
from pnews.split import _ts
from pnews.enrich import ENTITY_TYPES, _basic_norm, _fold, build_input, entity_key, line_key, load_aliases, load_type_fixes

VERDICTS = ("ok", "wrong_type", "not_entity", "wrong_name")
WORKSHEET_FIELDS = ["row", "item_no", "item_id", "source_id", "recall_item", "entity_id", "name", "type", "mention",
                    "context", "verdict", "correct_value", "note"]
MISSED_FIELDS = ["item_id", "name", "type", "mention", "note"]
REVIEW_FIELDS = ["id", "kind", "type", "entity", "other", "items", "other_items", "affected_items", "suggestion",
                 "action", "note"]
BOILERPLATE_FIELDS = ["source_id", "line_items", "mentions_dropped", "entities", "line"]


# ---------------------------------------------------------------- loading


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"seed", "sample_size", "recall_items", "recall_max_words", "entities_per_item", "spacy_model",
               "spacy_types", "near_duplicate_ratio", "high_degree_top", "review_top", "tech_sources",
               "boilerplate_thresholds"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_inputs(args, item_ids: set[str]) -> dict[str, dict]:
    """item_id -> the exact model input (title, text) pnews.enrich used."""
    max_words = yaml.safe_load(args.enrich_config.read_text(encoding="utf-8"))["max_input_words"]
    content = load_content(args.content)
    return {i["item_id"]: build_input(i, content.get(i["item_id"]), max_words)
            for i in load_items(args.items) if i["item_id"] in item_ids}


def v1_rows(rows: list[dict], args) -> list[dict]:
    """Only v1's items (collected up to the split's freeze_at): steps 1-2 validate the entities v1
    used, and entities.jsonl also holds the items the feed collected later."""
    freeze = _ts(yaml.safe_load(args.split_config.read_text(encoding="utf-8"))["freeze_at"])
    seen = {i["item_id"]: i["first_seen_at"] for i in load_items(args.items)}
    return [r for r in rows if _ts(seen[r["item_id"]]) <= freeze]


def group_of(source_id: str, cfg: dict) -> str:
    return "tech" if source_id in cfg["tech_sources"] else "non-tech"


def norm(s: str) -> str:
    """Matching form for comparing names across systems: basic norm, no leading "the", no possessive."""
    s = _basic_norm(s)
    s = re.sub(r"^the ", "", s)
    return re.sub(r"'s$", "", s)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def guard(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"{path} exists and may hold your annotations; use --force to overwrite")


def pct(a: int, b: int) -> str:
    return f"{a / b:.1%}" if b else "n/a"


# ---------------------------------------------------------------- step 1: sample


def draw_sample(candidates: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over sources in a seeded random order, a seeded random item from each, until n."""
    rng = random.Random(seed)
    by_src: dict[str, list[dict]] = defaultdict(list)
    for c in sorted(candidates, key=lambda r: r["item_id"]):
        by_src[c["source_id"]].append(c)
    for lst in by_src.values():
        rng.shuffle(lst)
    order = sorted(by_src)
    rng.shuffle(order)
    out: list[dict] = []
    while len(out) < n and any(by_src[s] for s in order):
        for s in order:
            if by_src[s] and len(out) < n:
                out.append(by_src[s].pop())
    return out


def pick_entities(entities: list[dict], k: int, seed: int, item_id: str) -> list[dict]:
    """Up to k entities, a random subset seeded per item, in their original order."""
    if len(entities) <= k:
        return list(entities)
    keep = sorted(random.Random(f"{seed}:{item_id}").sample(range(len(entities)), k))
    return [entities[i] for i in keep]


def context(title: str, text: str, mention: str, width: int = 90) -> str:
    full = f"{title}. {text}"
    m = re.search(re.escape(mention), full, re.IGNORECASE)
    if not m:
        return "(mention not found verbatim; check the article)"
    a, b = max(0, m.start() - width), min(len(full), m.end() + width)
    return ("…" if a else "") + full[a:m.start()] + "[" + full[m.start():m.end()] + "]" + full[m.end():b] + ("…" if b < len(full) else "")


def cmd_sample(args, cfg: dict) -> int:
    out_dir = args.out_dir
    worksheet, missed = out_dir / "entity_worksheet.csv", out_dir / "missed_entities.csv"
    guard(worksheet, args.force)
    guard(missed, args.force)
    rows = v1_rows([r for r in load_jsonl(args.entities) if r["status"] == "ok" and r["text_source"] == "article"], args)
    if not rows:
        raise SystemExit(f"no items with article text and status ok in {args.entities}; run pnews.enrich first")
    sample = draw_sample(rows, cfg["sample_size"], cfg["seed"])
    recall = [r["item_id"] for r in sample if r["input_words"] <= cfg["recall_max_words"]][: cfg["recall_items"]]
    inputs = load_inputs(args, {r["item_id"] for r in sample})

    ws_rows, md = [], [ARTICLES_HEADER]
    for n, r in enumerate(sample, 1):
        inp, is_recall = inputs[r["item_id"]], r["item_id"] in recall
        judged = r["entities"] if is_recall else pick_entities(r["entities"], cfg["entities_per_item"], cfg["seed"], r["item_id"])
        for e in judged:
            ws_rows.append({"row": len(ws_rows) + 1, "item_no": n, "item_id": r["item_id"], "source_id": r["source_id"],
                            "recall_item": "yes" if is_recall else "", "entity_id": e["entity_id"], "name": e["name"],
                            "type": e["type"], "mention": e["mention"],
                            "context": context(inp["title"], inp["text"], e["mention"]),
                            "verdict": "", "correct_value": "", "note": ""})
        listed = "; ".join(f"{e['name']} ({e['type']})" for e in r["entities"]) or "(none)"
        md.append(f"## {n}. {inp['title']}\n\n`{r['item_id']}` · {r['source_id']} · {inp['input_words']} words"
                  + f" · {len(judged)} of {len(r['entities'])} entities in the worksheet"
                  + (" · **recall item: list every missed named entity in missed_entities.csv**" if is_recall else "")
                  + f"\n\nExtracted: {listed}\n\n" + inp["text"] + "\n")

    write_csv(worksheet, WORKSHEET_FIELDS, ws_rows)
    write_csv(missed, MISSED_FIELDS, [])
    (out_dir / "articles.md").write_text("\n".join(md), encoding="utf-8")
    manifest = {"seed": cfg["seed"], "sample_size": len(sample), "candidates": len(rows), "items": [r["item_id"] for r in sample],
                "recall_items": recall, "entities_per_item": cfg["entities_per_item"],
                "entities_in_sample": sum(len(r["entities"]) for r in sample), "entities_file": str(args.entities),
                "prompt_versions": sorted({r["prompt_version"] for r in sample}),
                "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    (out_dir / "sample.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    srcs = Counter(r["source_id"] for r in sample)
    print(f"sampled {len(sample)} items from {len(srcs)} sources ({len(recall)} recall items), "
          f"{len(ws_rows)} of {manifest['entities_in_sample']} entities to judge "
          f"(up to {cfg['entities_per_item']} per item; all on recall items)")
    print(f"wrote {worksheet}, {missed}, {out_dir / 'articles.md'}, {out_dir / 'sample.json'}")
    return 0


ARTICLES_HEADER = """# Entity check: articles

How to fill in `entity_worksheet.csv` (one row per extracted entity; `context` shows the mention in [brackets]):

| verdict | when | correct_value |
|---|---|---|
| `ok` | a real named entity, right type, right canonical name | empty |
| `not_entity` | not a named entity (generic term, role, date, event, ...) | empty |
| `wrong_type` | a real entity with the wrong type | the right type: organization, person, product or location |
| `wrong_name` | right type, but `name` is not the entity's full canonical name | the right name |

If several apply, use the first in this order: not_entity, wrong_type, wrong_name.

For **recall items**, read the article below and add a row to `missed_entities.csv` for every named entity
of the four types that the extraction missed: `item_id`, `name` (canonical), `type`, `mention` (as written).
List each missed entity once per item.
"""


# ---------------------------------------------------------------- spaCy


def load_nlp(model: str):
    import spacy  # imported here: loading spaCy is slow and only these commands need it

    return spacy.load(model, exclude=["lemmatizer"])


def spacy_entities(nlp, texts: list[str], type_map: dict[str, str]) -> list[list[dict]]:
    """Mapped, de-duplicated (type, norm) entities per text; unmapped labels are ignored."""
    out = []
    for doc in nlp.pipe(texts, batch_size=32):
        seen, ents = set(), []
        for e in doc.ents:
            t = type_map.get(e.label_)
            key = (t, norm(e.text))
            if t and key[1] and key not in seen:
                seen.add(key)
                ents.append({"text": e.text, "label": e.label_, "type": t, "key": key[1]})
        out.append(ents)
    return out


def agreement(llm: list[dict], sp: list[dict]) -> tuple[list[tuple[dict, dict | None]], list[tuple[dict, bool]]]:
    """Per item: each LLM entity with its matching spaCy entity (or None); each spaCy entity with found-by-LLM.
    A match is the same normalized text: the LLM's mention or canonical name vs. spaCy's span."""
    sp_by_key = {e["key"]: e for e in sp}
    llm_keys = {k for e in llm for k in (norm(e["mention"]), norm(e["name"]))}
    llm_side = [(e, sp_by_key.get(norm(e["mention"])) or sp_by_key.get(norm(e["name"]))) for e in llm]
    sp_side = [(e, e["key"] in llm_keys) for e in sp]
    return llm_side, sp_side


def cmd_spacy(args, cfg: dict) -> int:
    rows = v1_rows([r for r in load_jsonl(args.entities) if r["status"] == "ok"], args)
    inputs = load_inputs(args, {r["item_id"] for r in rows})
    nlp = load_nlp(cfg["spacy_model"])
    texts = [f"{inputs[r['item_id']]['title']}\n\n{inputs[r['item_id']]['text']}" for r in rows]
    print(f"running spaCy {cfg['spacy_model']} on {len(rows)} items ...")
    sp_all = spacy_entities(nlp, texts, cfg["spacy_types"])
    out = args.out_dir / "spacy_entities.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r, ents in zip(rows, sp_all):
            fh.write(json.dumps({"item_id": r["item_id"], "model": cfg["spacy_model"], "entities": ents}, ensure_ascii=False) + "\n")

    # Counters keyed by (dimension, value): ("type", "person"), ("group", "tech"), ("all", "all").
    llm_n, llm_found, same_type, sp_n, sp_found = Counter(), Counter(), Counter(), Counter(), Counter()
    for r, sp in zip(rows, sp_all):
        g = group_of(r["source_id"], cfg)
        llm_side, sp_side = agreement(r["entities"], sp)
        for e, m in llm_side:
            for k in (("all", "all"), ("type", e["type"]), ("group", g)):
                llm_n[k] += 1
                llm_found[k] += m is not None
                same_type[k] += m is not None and m["type"] == e["type"]
        for e, found in sp_side:
            for k in (("all", "all"), ("type", e["type"]), ("group", g)):
                sp_n[k] += 1
                sp_found[k] += found

    lines = [f"# LLM vs. spaCy entities ({cfg['spacy_model']})", "",
             f"{len(rows)} items. A match is the same normalized text (LLM mention or name vs. spaCy span). "
             "spaCy labels mapped to our types: " + ", ".join(f"{k}→{v}" for k, v in cfg["spacy_types"].items()) + ".", "",
             "| slice | LLM entities | found by spaCy | same type when found | spaCy entities | found by LLM |",
             "|---|---:|---:|---:|---:|---:|"]
    keys = [("all", "all")] + [("type", t) for t in ENTITY_TYPES] + [("group", "tech"), ("group", "non-tech")]
    for k in keys:
        lines.append(f"| {k[1]} | {llm_n[k]} | {pct(llm_found[k], llm_n[k])} | {pct(same_type[k], llm_found[k])} "
                     f"| {sp_n[k]} | {pct(sp_found[k], sp_n[k])} |")
    table = "\n".join(lines) + "\n"
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "entity_spacy_agreement.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {out} and {args.tables / 'entity_spacy_agreement.md'}")
    return 0


# ---------------------------------------------------------------- step 1: score


def gold_entities(ws: list[dict], missed: list[dict]) -> list[dict]:
    """Real entities of one item: LLM entities not marked not_entity (with corrections) + missed ones."""
    gold = []
    for r in ws:
        if r["verdict"] == "not_entity":
            continue
        name = r["correct_value"] if r["verdict"] == "wrong_name" else r["name"]
        etype = r["correct_value"] if r["verdict"] == "wrong_type" else r["type"]
        gold.append({"type": etype, "keys": {norm(r["mention"]), norm(r["name"]), norm(name)}})
    for m in missed:
        gold.append({"type": m["type"], "keys": {norm(m["name"]), norm(m["mention"] or m["name"])}})
    return gold


def score_spacy(sp: list[dict], gold: list[dict]) -> tuple[int, int, int]:
    """(spaCy entities matched to a gold entity, gold entities matched, matched with the right type)."""
    used, matched, typed = set(), 0, 0
    for e in sp:
        for i, g in enumerate(gold):
            if i not in used and e["key"] in g["keys"]:
                used.add(i)
                matched += 1
                typed += e["type"] == g["type"]
                break
    return matched, len(used), typed


def check_annotations(ws: list[dict], missed: list[dict], recall: set[str], partial: bool) -> list[dict]:
    bad = [r["row"] for r in ws if r["verdict"] and r["verdict"] not in VERDICTS]
    if bad:
        raise SystemExit(f"rows {', '.join(bad)}: verdict must be one of {', '.join(VERDICTS)}")
    for r in ws:
        if r["verdict"] == "wrong_type" and r["correct_value"] not in ENTITY_TYPES:
            raise SystemExit(f"row {r['row']}: wrong_type needs correct_value in {list(ENTITY_TYPES)}")
        if r["verdict"] == "wrong_name" and not r["correct_value"]:
            raise SystemExit(f"row {r['row']}: wrong_name needs the right name in correct_value")
    for m in missed:
        if m["item_id"] not in recall or m["type"] not in ENTITY_TYPES or not m["name"]:
            raise SystemExit(f"missed_entities.csv: {m} needs a recall item_id, a name and a type in {list(ENTITY_TYPES)}")
    blank = [r["row"] for r in ws if not r["verdict"]]
    if blank and not partial:
        raise SystemExit(f"{len(blank)} rows have no verdict yet (first: {', '.join(blank[:10])}); use --partial to score the rest")
    return [r for r in ws if r["verdict"]]


def cmd_score(args, cfg: dict) -> int:
    manifest = json.loads((args.out_dir / "sample.json").read_text(encoding="utf-8"))
    recall = set(manifest["recall_items"])
    ws = check_annotations(read_csv(args.out_dir / "entity_worksheet.csv"), read_csv(args.out_dir / "missed_entities.csv"),
                           recall, args.partial)
    missed = read_csv(args.out_dir / "missed_entities.csv")

    def precision_rows(rows: list[dict]) -> tuple[int, int, int, int]:
        n = len(rows)
        real = sum(r["verdict"] != "not_entity" for r in rows)
        typed = sum(r["verdict"] in ("ok", "wrong_name") for r in rows)
        ok = sum(r["verdict"] == "ok" for r in rows)
        return n, real, typed, ok

    lines = ["# Entity validation: expert check", "",
             f"Seeded sample (seed {manifest['seed']}) of {manifest['sample_size']} items across sources; "
             f"{len(ws)} extracted entities judged by the author"
             + (f" (up to {manifest['entities_per_item']} random entities per item, all on the recall items)"
                if manifest.get("entities_per_item") else "") + f". Prompt: {', '.join(manifest['prompt_versions'])}.", "",
             "## Precision (all sampled items)", "",
             "| slice | entities | real entities (precision) | right type, of real | fully correct |",
             "|---|---:|---:|---:|---:|"]
    slices = [("all", ws)] + [(t, [r for r in ws if r["type"] == t]) for t in ENTITY_TYPES] + \
             [(g, [r for r in ws if group_of(r["source_id"], cfg) == g]) for g in ("tech", "non-tech")]
    for name, rows in slices:
        n, real, typed, ok = precision_rows(rows)
        lines.append(f"| {name} | {n} | {pct(real, n)} | {pct(typed, real)} | {pct(ok, n)} |")
    errs = Counter(r["verdict"] for r in ws if r["verdict"] != "ok")
    lines += ["", "Errors: " + (", ".join(f"{k} {v}" for k, v in errs.most_common()) or "none")]
    boiler = [r for r in ws if "boilerplate" in r["note"].lower()]
    if boiler:  # marked by the author in `note` (decided Dec 12): a real name, but from page furniture, not the article
        lines.append(f"Page boilerplate (author's note): {len(boiler)} of {len(ws)} entities ({pct(len(boiler), len(ws))}), "
                     f"from {len({r['source_id'] for r in boiler})} sources; counted as real entities above. "
                     "The boilerplate rule removes such mentions from the feed's entities (step 4).")
    lines.append("")

    # Recall items: LLM vs. spaCy against the same gold set.
    nlp = load_nlp(cfg["spacy_model"])
    inputs = load_inputs(args, recall)
    ids = sorted(recall)
    sp_all = spacy_entities(nlp, [f"{inputs[i]['title']}\n\n{inputs[i]['text']}" for i in ids], cfg["spacy_types"])
    llm_n = llm_real = llm_typed = gold_n = sp_n = sp_matched = gold_hit = sp_typed = 0
    for i, sp in zip(ids, sp_all):
        rows = [r for r in ws if r["item_id"] == i]
        miss = [m for m in missed if m["item_id"] == i]
        gold = gold_entities(rows, miss)
        n, real, typed, _ = precision_rows(rows)
        llm_n, llm_real, llm_typed, gold_n = llm_n + n, llm_real + real, llm_typed + typed, gold_n + len(gold)
        m, hit, t = score_spacy(sp, gold)
        sp_n, sp_matched, gold_hit, sp_typed = sp_n + len(sp), sp_matched + m, gold_hit + hit, sp_typed + t
    lines += [f"## LLM vs. spaCy on the {len(ids)} recall items", "",
              f"Gold set: real entities the LLM found plus the {len([m for m in missed if m['item_id'] in recall])} "
              f"the author listed as missed ({gold_n} in total). spaCy model: {cfg['spacy_model']}.", "",
              "| system | entities | precision | recall | right type, of matched |", "|---|---:|---:|---:|---:|",
              f"| LLM | {llm_n} | {pct(llm_real, llm_n)} | {pct(llm_real, gold_n)} | {pct(llm_typed, llm_real)} |",
              f"| spaCy | {sp_n} | {pct(sp_matched, sp_n)} | {pct(gold_hit, gold_n)} | {pct(sp_typed, sp_matched)} |", ""]
    table = "\n".join(lines)
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "entity_validation.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {args.tables / 'entity_validation.md'}")
    return 0


# ---------------------------------------------------------------- step 3: rules


def graph_stats(rows: list[dict]) -> dict:
    """Entity counts and how many items share at least one entity with another item."""
    ent_items: dict[str, set] = defaultdict(set)
    for r in rows:
        for e in r["entities"]:
            ent_items[e["entity_id"]].add(r["item_id"])
    shared = {i for its in ent_items.values() if len(its) > 1 for i in its}
    return {"items": len(rows), "distinct_entities": len(ent_items),
            "entities_in_2plus_items": sum(len(v) > 1 for v in ent_items.values()),
            "items_sharing_an_entity": len(shared), "isolated_items": len(rows) - len(shared)}


def _digits(s: str) -> list[str]:
    return re.findall(r"\d+", s)


def find_issues(rows: list[dict], ratio: float, top: int) -> list[dict]:
    ents: dict[str, dict] = {}
    for r in rows:
        for e in r["entities"]:
            d = ents.setdefault(e["entity_id"], {"name": e["name"], "type": e["type"], "items": set()})
            d["items"].add(r["item_id"])
    issues = []

    # One normalized name under several types.
    by_name: dict[str, dict[str, str]] = defaultdict(dict)
    for eid, d in ents.items():
        by_name[eid.split(":", 1)[1]][d["type"]] = eid
    for key, types in sorted(by_name.items()):
        if len(types) > 1:
            counts = {t: len(ents[eid]["items"]) for t, eid in types.items()}
            best = max(sorted(counts), key=counts.get)
            issues.append({"kind": "type_conflict", "type": "/".join(sorted(types)), "entity": ents[types[best]]["name"],
                           "other": "", "items": sum(counts.values()), "other_items": "",
                           "affected_items": sum(counts.values()) - counts[best],
                           "suggestion": f"type:{best} (" + ", ".join(f"{t} {c}" for t, c in sorted(counts.items())) + ")"})

    # Near-duplicate names of the same type. Names that differ in their numbers (GPT-4 vs GPT-5) are not duplicates.
    pairs: set[tuple[str, str]] = set()
    for etype in ENTITY_TYPES:
        names = sorted(eid for eid, d in ents.items() if d["type"] == etype)
        keys = {eid: eid.split(":", 1)[1] for eid in names}
        compact = {eid: re.sub(r"[\s\-.'’_]", "", keys[eid]) for eid in names}
        blocks: dict[str, list[str]] = defaultdict(list)
        for eid in names:
            blocks[compact[eid][:3]].append(eid)
        for block in blocks.values():
            for i, a in enumerate(block):
                for b in block[i + 1:]:
                    if _digits(keys[a]) != _digits(keys[b]):
                        continue
                    if compact[a] == compact[b] or difflib.SequenceMatcher(None, keys[a], keys[b]).ratio() >= ratio:
                        pairs.add((a, b))
        if etype == "person":  # "Altman" -> "Sam Altman" when exactly one full name ends with it
            full = [eid for eid in names if len(keys[eid].split()) > 1]
            for eid in names:
                if len(keys[eid].split()) == 1:
                    match = [f for f in full if keys[f].split()[-1] == keys[eid]]
                    if len(match) == 1:
                        pairs.add(tuple(sorted((eid, match[0]))))
    for a, b in sorted(pairs):
        keep, other = sorted((a, b), key=lambda e: (-len(ents[e]["items"]), -len(ents[e]["name"]), e))
        if ents[keep]["type"] == "person" and len(ents[other]["name"].split()) > len(ents[keep]["name"].split()):
            keep, other = other, keep  # prefer the full name for people
        issues.append({"kind": "near_duplicate", "type": ents[keep]["type"], "entity": ents[keep]["name"],
                       "other": ents[other]["name"], "items": len(ents[keep]["items"]),
                       "other_items": len(ents[other]["items"]), "affected_items": len(ents[other]["items"]),
                       "suggestion": f"merge {ents[other]['name']!r} into {ents[keep]['name']!r}"})

    # Entities in the most items: hubs may be ambiguous or over-merged (Week 5a: degree in a knowledge graph).
    n_items = len(rows)
    for eid, d in sorted(ents.items(), key=lambda kv: (-len(kv[1]["items"]), kv[0]))[:top]:
        issues.append({"kind": "high_degree", "type": d["type"], "entity": d["name"], "other": "", "items": len(d["items"]),
                       "other_items": "", "affected_items": "", "suggestion": f"check: one entity? ({len(d['items']) / n_items:.1%} of items)"})
    return [{"id": n, **i, "action": "", "note": ""} for n, i in enumerate(issues, 1)]


def select_for_review(issues: list[dict], top: int) -> tuple[list[dict], dict]:
    """The `top` fix candidates (type conflicts, near-duplicates) that change the most items, then every
    high-degree row; renumbered. Also what was left out, for the report."""
    fixes = [i for i in issues if i["kind"] != "high_degree"]
    ranked = sorted(fixes, key=lambda i: (-i["affected_items"], -i["items"], i["id"]))
    kept = sorted(ranked[:top], key=lambda i: i["id"]) + [i for i in issues if i["kind"] == "high_degree"]
    info = {"candidates": len(fixes), "kept": min(top, len(fixes)),
            "affected_total": sum(i["affected_items"] for i in fixes),
            "affected_kept": sum(i["affected_items"] for i in ranked[:top])}
    return [{**i, "id": n} for n, i in enumerate(kept, 1)], info


def stats_table(title: str, before: dict, after: dict | None = None) -> str:
    lines = [f"# {title}", "", "| measure | " + ("before | after |" if after else "value |"),
             "|---|---:|" + ("---:|" if after else "")]
    for k in before:
        lines.append(f"| {k.replace('_', ' ')} | {before[k]} |" + (f" {after[k]} |" if after else ""))
    return "\n".join(lines) + "\n"


def cmd_rules(args, cfg: dict) -> int:
    review = args.out_dir / "entity_review.csv"
    guard(review, args.force)
    rows = [r for r in load_jsonl(fixed_path(args)) if r["status"] == "ok"]
    found = find_issues(rows, cfg["near_duplicate_ratio"], cfg["high_degree_top"])
    issues, info = select_for_review(found, cfg["review_top"])
    write_csv(review, REVIEW_FIELDS, issues)
    found_kinds, kinds = Counter(i["kind"] for i in found), Counter(i["kind"] for i in issues)
    s = graph_stats(rows)
    rule = rows[0].get("boilerplate_min_items") if rows else None
    fixed = rows[0].get("review_fixes") if rows else False
    note = (f" (feed's entities, all items; boilerplate rule: {f'lines in {rule}+ items' if rule else 'off'}; "
            f"review fixes: {'already applied' if fixed else 'none yet'})")
    table = (stats_table("Entity graph" + note, s)
             + "\nIssues found: " + ", ".join(f"{k} {v}" for k, v in found_kinds.items())
             + f". For review: the {info['kept']} of {info['candidates']} fix candidates that change the most items "
             f"({info['affected_kept']} of {info['affected_total']} item changes), plus the high-degree list: "
             + ", ".join(f"{k} {v}" for k, v in kinds.items()) + "\n")
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "entity_rules.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {review}: fill in `action` (merge / type / type:<type> / keep) and run `pnews.audit apply`")
    return 0


# ---------------------------------------------------------------- step 3: apply


def decisions(review: list[dict]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Approved review rows -> ({canonical: [aliases]}, {name: type})."""
    aliases: dict[str, list[str]] = defaultdict(list)
    types: dict[str, str] = {}
    def set_type(r: dict, name: str, etype: str) -> None:
        if etype not in ENTITY_TYPES:
            raise SystemExit(f"review row {r['id']}: type {etype!r} is not one of {list(ENTITY_TYPES)}")
        if types.get(name, etype) != etype:
            raise SystemExit(f"review row {r['id']}: {name!r} already gets type {types[name]!r} from another row")
        types[name] = etype

    for r in review:
        raw = r["action"].strip()
        action = raw.lower()
        if action in ("", "keep"):
            continue
        if action.startswith("merge:"):
            # Any row: merge `entity` into another entity by name (Dec 12, author: e.g. Calif -> California), with
            # an optional type for the merged entity, so mentions the model typed differently end up as one.
            parts = raw.split(":")
            target, etype = parts[1].strip(), (parts[2].strip().lower() if len(parts) > 2 else None)
            if not target or len(parts) > 3:
                raise SystemExit(f"review row {r['id']}: write merge:<name> or merge:<name>:<type>, not {raw!r}")
            aliases[target].append(r["entity"])
            if etype:
                set_type(r, target, etype)
        elif r["kind"] == "near_duplicate" and action == "merge":
            aliases[r["entity"]].append(r["other"])
        elif r["kind"] == "type_conflict" and action.startswith("type"):
            set_type(r, r["entity"], action.split(":", 1)[1] if ":" in action else r["suggestion"].split()[0].split(":", 1)[1])
        else:
            raise SystemExit(f"review row {r['id']} ({r['kind']}): action {r['action']!r} not allowed "
                             "(near_duplicate: merge/keep; type_conflict: type, type:<type>, keep; high_degree: keep; "
                             "any row: merge:<name> or merge:<name>:<type>)")
    return dict(aliases), types


def rekey(rows: list[dict], aliases: dict[str, str], type_fixes: dict[str, str]) -> list[dict]:
    """Rows with entity ids recomputed under extra aliases and type fixes (what pnews.enrich will produce)."""
    out = []
    for r in rows:
        seen, ents = set(), []
        for e in r["entities"]:
            canonical = aliases.get(_basic_norm(e["name"]), e["name"])
            etype = type_fixes.get(_basic_norm(canonical), e["type"])
            eid, name = entity_key(etype, canonical, aliases)
            if eid not in seen:
                seen.add(eid)
                ents.append({**e, "entity_id": eid, "name": name, "type": etype})
        out.append({**r, "entities": ents})
    return out


def cmd_apply(args, cfg: dict) -> int:
    review = read_csv(args.out_dir / "entity_review.csv")
    merge, types = decisions(review)
    header = ("# Generated by `pnews.audit apply` from data/audit/entity_review.csv; do not edit by hand.\n"
              "# Applied by pnews.enrich after config/entity_aliases.yml. Rebuild: uv run python -m pnews.enrich\n")
    body = yaml.safe_dump({"aliases": merge, "types": types}, sort_keys=True, allow_unicode=True)
    args.fixes.write_text(header + body, encoding="utf-8")

    # Every column rebuilt from the cache as pnews.enrich does, so a rerun of apply gives the same table.
    ecfg, jobs, cache = feed_jobs(args)
    mw, rule, hand = ecfg["max_input_words"], ecfg.get("boilerplate_min_items"), load_aliases(args.aliases)
    ok = lambda rows: graph_stats([r for r in rows if r["status"] == "ok"])
    cols = {"raw (v1's entities)": ok(enrich.fixed_outputs(jobs, cache, hand, {}, None, mw)),
            f"boilerplate rule ({rule}+ items)" if rule else "boilerplate rule (off)": ok(enrich.fixed_outputs(jobs, cache, hand, {}, rule, mw)),
            "+ review fixes (feed's entities)": ok(enrich.fixed_outputs(jobs, cache, load_aliases(args.aliases, args.fixes),
                                                                        load_type_fixes(args.fixes), rule, mw, True))}
    first = next(iter(cols.values()))
    table = "\n".join(["# Entity graph, all items: raw, after the boilerplate rule, after the review fixes", "",
                        "| measure | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
                       + [f"| {k.replace('_', ' ')} | " + " | ".join(str(c[k]) for c in cols.values()) + " |" for k in first])
    table += f"\n\nApproved: {sum(len(v) for v in merge.values())} merges, {len(types)} type fixes " \
             f"(of {len(review)} review rows). v1's entities.jsonl never gets the rule or the fixes.\n"
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "entity_rules.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {args.fixes}; now rebuild the feed's entities (no API calls): uv run python -m pnews.enrich --limit 0")
    return 0


# ---------------------------------------------------------------- step 4: boilerplate


def fixed_path(args) -> Path:
    """The feed's entities: --fixed-entities, else <entities>_fixed.jsonl (as pnews.enrich names it)."""
    return args.fixed_entities or args.entities.with_name(f"{args.entities.stem}_fixed{args.entities.suffix}")


def boilerplate_report(jobs: list[tuple], cache: dict, aliases: dict[str, str], thresholds: list[int],
                       max_words: int) -> tuple[str, list[dict]]:
    """What the boilerplate rule removes at each threshold (review fixes left out, so only the rule
    shows), per source, and the lines that cause the drops at the lowest threshold."""
    texts: dict[str, list[str]] = defaultdict(list)
    for item, *_, raw in jobs:
        texts[item["source_id"]].append(raw)
    n_items = Counter(item["source_id"] for item, *_ in jobs)
    base = enrich.fixed_outputs(jobs, cache, aliases, {}, None, max_words)
    cols, per_source, lowest = {"off": base}, defaultdict(dict), None
    for t in sorted(thresholds):
        cols[f"{t}+ items"] = outs = enrich.fixed_outputs(jobs, cache, aliases, {}, t, max_words)
        drops = Counter(o["source_id"] for o in outs for d in o["dropped"] if d["reason"] == enrich.BOILERPLATE)
        for src, c in drops.items():
            per_source[src][t] = c
        lowest = lowest or (t, outs)
    measures = {"lines flagged": lambda k, o: sum(len(v) for v in enrich.boilerplate_lines(texts, int(k.split("+")[0])).values())
                if k != "off" else 0,
                "mentions dropped as boilerplate": lambda k, o: sum(d["reason"] == enrich.BOILERPLATE for r in o for d in r["dropped"]),
                "item-entity links": lambda k, o: sum(len(r["entities"]) for r in o)}
    stats = {k: graph_stats([r for r in o if r["status"] == "ok"]) for k, o in cols.items()}
    lines = ["# Boilerplate rule: what each threshold removes (feed's entities, all items)", "",
             "A line that appears in at least N items of the same source does not count for grounding; an entity "
             "mentioned only in such lines is dropped. Review fixes are left out here, so only the rule shows. "
             "v1's entities (entities.jsonl) never get the rule.", "",
             "| measure | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, f in measures.items():
        lines.append(f"| {name} | " + " | ".join(str(f(k, o)) for k, o in cols.items()) + " |")
    for key in next(iter(stats.values())):
        lines.append(f"| {key.replace('_', ' ')} | " + " | ".join(str(s[key]) for s in stats.values()) + " |")
    ts = sorted(thresholds)
    lines += ["", "Mentions dropped per source (sources with any):", "",
              "| source | items | " + " | ".join(f"{t}+" for t in ts) + " |", "|---|---:|" + "---:|" * len(ts)]
    for src in sorted(per_source, key=lambda s: (-per_source[s].get(ts[0], 0), s)):
        lines.append(f"| {src} | {n_items[src]} | " + " | ".join(str(per_source[src].get(t, 0)) for t in ts) + " |")

    # Which lines cause the drops at the lowest threshold (the author's spot-check list).
    t0, outs0 = lowest
    flagged = enrich.boilerplate_lines(texts, t0)
    line_items = {src: Counter(k for doc in docs for k in {line_key(l) for l in doc.splitlines()} if k)
                  for src, docs in texts.items()}
    raw_of = {item["item_id"]: raw for item, *_, raw in jobs}
    per_line: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for o in outs0:
        mine = {line_key(l) for l in raw_of[o["item_id"]].splitlines()} & flagged.get(o["source_id"], set())
        for d in o["dropped"]:
            if d["reason"] != enrich.BOILERPLATE:
                continue
            for line in mine:
                if enrich.mention_in_text(d["mention"], _fold(line)):
                    per_line[(o["source_id"], line)][d["name"]] += 1
    csv_rows = [{"source_id": src, "line_items": line_items[src][line], "mentions_dropped": sum(c.values()),
                 "entities": "; ".join(f"{n} {k}" for n, k in c.most_common()), "line": line[:300]}
                for (src, line), c in per_line.items()]
    # The line breaks ties: per_line fills in set order, which changes between runs (string hashing).
    csv_rows.sort(key=lambda r: (r["source_id"], -r["line_items"], -r["mentions_dropped"], r["line"]))
    lines += ["", f"Lines that cause drops at {t0}+ items: {len(csv_rows)} (data/audit/boilerplate_lines.csv; `line_items` "
              "says from which threshold a line counts)."]
    return "\n".join(lines) + "\n", csv_rows


def feed_jobs(args) -> tuple[dict, list[tuple], dict]:
    """pnews.enrich's settings, inputs (all items with a content record, sources in feeds.yml) and cache."""
    ecfg = enrich.load_config(args.enrich_config)
    feeds = {f["id"]: f for f in load_feeds(args.feeds)}
    content = load_content(args.content)
    items = [i for i in load_items(args.items) if i["source_id"] in feeds and i["item_id"] in content]
    return ecfg, enrich.make_jobs(ecfg, items, content, feeds), enrich.load_cache(args.cache)


def cmd_boilerplate(args, cfg: dict) -> int:
    ecfg, jobs, cache = feed_jobs(args)
    table, rows = boilerplate_report(jobs, cache, load_aliases(args.aliases), cfg["boilerplate_thresholds"],
                                     ecfg["max_input_words"])
    write_csv(args.out_dir / "boilerplate_lines.csv", BOILERPLATE_FIELDS, rows)
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "entity_boilerplate.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {args.out_dir / 'boilerplate_lines.csv'}; set boilerplate_min_items in {args.enrich_config}, "
          "then rebuild: uv run python -m pnews.enrich --limit 0")
    return 0


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["sample", "score", "spacy", "rules", "apply", "boilerplate"])
    ap.add_argument("--config", type=Path, default=Path("config/audit.yml"))
    ap.add_argument("--enrich-config", type=Path, default=Path("config/enrich.yml"))
    ap.add_argument("--entities", type=Path, default=Path("data/enrichment/entities.jsonl"), help="v1's entities (steps 1-2)")
    ap.add_argument("--fixed-entities", type=Path, default=None,
                    help="the feed's entities (steps 3-4; default: <entities>_fixed.jsonl)")
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--cache", type=Path, default=Path("data/enrichment/cache.jsonl"))
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--split-config", type=Path, default=Path("config/split.yml"),
                    help="its freeze_at: steps 1-2 use only items collected up to it (v1's)")
    ap.add_argument("--content", type=Path, default=Path("data/content.jsonl"))
    ap.add_argument("--aliases", type=Path, default=Path("config/entity_aliases.yml"))
    ap.add_argument("--fixes", type=Path, default=Path("config/entity_fixes.yml"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/audit"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    ap.add_argument("--force", action="store_true", help="overwrite files you may have annotated")
    ap.add_argument("--partial", action="store_true", help="score: ignore rows without a verdict")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return {"sample": cmd_sample, "score": cmd_score, "spacy": cmd_spacy, "rules": cmd_rules,
            "apply": cmd_apply, "boilerplate": cmd_boilerplate}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
