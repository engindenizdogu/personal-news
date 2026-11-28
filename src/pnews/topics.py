"""Topic assignment with a decision model: 1-3 topics per item from config/topics.yml.

For each selected item, one request to the decision model (config/decisions.yml, `topics`)
with the article as `state` and one yes/no (noul) question per topic, keyed by topic id.
The model can only answer the questions it is given, so it cannot invent or rename a topic.

Selection rule (code, on cached probabilities): topics with P(yes) >= threshold, highest
first, at most max_topics; if none reaches the threshold, the single most likely topic
(`below_threshold: true`). Refused or missing answers count as "not answered", not "no".

Caching: every response with at least one usable answer is stored raw in data/topics/cache.jsonl, keyed by a hash of
(model, prompt version, state, questions). The topic list and its descriptions are part of
the questions, so editing the list changes the key. A cached input is never sent again;
changing the threshold or max_topics re-selects from the cache without API calls. A response
where every question was refused or malformed is not cached, so the next run asks again.

Output: data/topics/topics.jsonl, rebuilt on every run, one row per item with a cached
answer: `topics` (selected ids, most likely first) and `probs` (P(yes) for every topic).

Which items: as in pnews.enrich, those with a record in data/content.jsonl; the article
text is used, else the feed summary (`text_source`). Only sources in config/feeds.yml.

Usage:
    uv run python -m pnews.topics --dry-run          # show the first request; no API calls
    uv run python -m pnews.topics --limit 1          # one request, to check it works and its cost
    uv run python -m pnews.topics --per-source 3     # pilot: first 3 selected items of each source
    uv run python -m pnews.topics                    # everything selected and not yet cached
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from pnews.collect import load_feeds
from pnews.content import load_content, load_items
from pnews.decisions import call_decisions, noul_probability
from pnews.enrich import ApiError, RateLimiter, append_jsonl, build_input, get_api_key, load_cache, write_jsonl

# ---------------------------------------------------------------- config / prompt


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"api_url", "max_input_words", "min_interval_s", "topics"} - cfg.keys()
    missing |= {f"topics.{k}" for k in ("model", "topics_file", "prompt_file", "prompt_version", "threshold", "max_topics")
                if k not in (cfg.get("topics") or {})}
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def load_topics(path: Path) -> dict:
    """{"version", "status", "topics": [{"id", "desc"}]} from config/topics.yml."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    topics = data.get("topics") or []
    ids = [t.get("id") for t in topics]
    if not topics or not all(isinstance(i, str) and re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in ids):
        raise ValueError(f"{path}: every topic needs a snake_case id")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate topic ids")
    if not all(isinstance(t.get("desc"), str) and t["desc"].strip() for t in topics):
        raise ValueError(f"{path}: every topic needs a desc")
    if not data.get("version"):
        raise ValueError(f"{path}: missing version")
    return {"version": data["version"], "status": data.get("status"), "topics": topics}


def load_question(path: Path) -> str:
    """The question template; the leading <!-- --> comment is documentation, not prompt."""
    text = re.sub(r"\A\s*<!--.*?-->\s*", "", path.read_text(encoding="utf-8"), flags=re.S).strip()
    if "{desc}" not in text:
        raise ValueError(f"{path}: the question needs a {{desc}} placeholder")
    return text


# ---------------------------------------------------------------- request


def build_questions(template: str, topics: list[dict]) -> dict:
    return {t["id"]: {"type": "noul", "instructions": template.replace("{desc}", t["desc"].strip())} for t in topics}


def build_state(source_name: str, inp: dict) -> str:
    # The article is untrusted data; a decision model only returns probabilities for our questions.
    return f"Source: {source_name}\nTitle: {inp['title']}\n\n{inp['text']}".strip()


def input_hash(model: str, prompt_version: str, state: str, questions: dict) -> str:
    key = {"model": model, "prompt_version": prompt_version, "state": state, "questions": questions}
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- selection


def select_topics(probs: dict[str, float], threshold: float, max_topics: int) -> tuple[list[str], bool]:
    """(selected ids, below_threshold). Highest probability first; ties broken by id."""
    ranked = sorted(probs, key=lambda t: (-probs[t], t))
    chosen = [t for t in ranked if probs[t] >= threshold][:max_topics]
    if chosen or not ranked:
        return chosen, False
    return ranked[:1], True


def derive_output(item: dict, inp: dict, row: dict, topics: dict, threshold: float, max_topics: int) -> dict:
    """Validated output for one item from its cache row (no API calls)."""
    ids = [t["id"] for t in topics["topics"]]
    answers = row["response"]["answers"]
    probs, refused, missing = {}, [], []
    for tid in ids:
        if tid not in answers:
            missing.append(tid)
            continue
        p = noul_probability(answers[tid])
        if p is None:
            refused.append(tid)  # refusal or malformed answer: not answered
        else:
            probs[tid] = p
    chosen, below = select_topics(probs, threshold, max_topics)
    status = "ok" if len(probs) == len(ids) else ("partial" if probs else "fallback")
    return {
        "item_id": item["item_id"],
        "source_id": item["source_id"],
        "status": status,
        "topics": chosen,
        "below_threshold": below,
        "probs": {t: round(p, 4) for t, p in probs.items()},
        "refused": refused,
        "missing": missing,
        "unexpected": sorted(set(answers) - set(ids)),
        "text_source": inp["text_source"],
        "input_words": inp["input_words"],
        "truncated": inp["truncated"],
        "input_hash": row["input_hash"],
        "model": row["model"],
        "prompt_version": row["prompt_version"],
        "topics_version": row["topics_version"],
        "threshold": threshold,
        "max_topics": max_topics,
    }


# ---------------------------------------------------------------- run


def run(args) -> int:
    cfg = load_config(args.config)
    tcfg = cfg["topics"]
    topics = load_topics(Path(tcfg["topics_file"]))
    questions = build_questions(load_question(Path(tcfg["prompt_file"])), topics["topics"])
    if topics["status"] != "frozen":
        print(f"note: topic list {topics['version']} is '{topics['status']}', not frozen (fine for a pilot)")

    feeds = {f["id"]: f for f in load_feeds(args.feeds)}
    if args.source:
        unknown = sorted(set(args.source) - feeds.keys())
        if unknown:
            raise SystemExit(f"--source not in {args.feeds}: {', '.join(unknown)}")
    sources = set(args.source) if args.source else set(feeds)

    content = load_content(args.content)
    items = [i for i in load_items(args.items)
             if i["source_id"] in sources and (args.all_items or i["item_id"] in content)]
    if args.per_source is not None:
        # First N selected items of each source, in items.jsonl order (deterministic pilot sample).
        taken: Counter = Counter()
        sample = []
        for i in items:
            if taken[i["source_id"]] < args.per_source:
                taken[i["source_id"]] += 1
                sample.append(i)
        items = sample

    jobs = []
    for item in items:
        inp = build_input(item, content.get(item["item_id"]), cfg["max_input_words"])
        state = build_state(feeds[item["source_id"]]["name"], inp)
        jobs.append((item, inp, state, input_hash(tcfg["model"], tcfg["prompt_version"], state, questions)))

    cache = load_cache(args.cache)
    todo = [j for j in jobs if j[3] not in cache]
    cached = len(jobs) - len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(jobs)} items selected, {cached} cached, {len(todo)} to send; "
          f"{len(questions)} questions per request, model {tcfg['model']}")

    if args.dry_run:
        for item, inp, state, _ in todo[:1]:
            print(f"\n--- {item['item_id']} ({item['source_id']}, {inp['text_source']}, {inp['input_words']} words)")
            print("state:", state[:500])
            first = next(iter(questions.items()))
            print("questions (first of", len(questions), "):", json.dumps(dict([first]), ensure_ascii=False))
        return 0

    api_errors, cost = 0, 0.0
    if todo:
        api_key = get_api_key(args.env_file)
        if not api_key:
            raise SystemExit(f"OPENROUTER_API_KEY is not set: add it to {args.env_file} (see .env.example)")
        limiter = RateLimiter(cfg["min_interval_s"])
        for n, (item, inp, state, h) in enumerate(todo, 1):
            try:
                response = call_decisions(cfg, tcfg["model"], state, questions, api_key, limiter)
            except ApiError as exc:
                api_errors += 1
                print(f"[{n}/{len(todo)}] API error {item['item_id']}: {exc}")
                continue  # not cached; the next run tries again
            if not any(noul_probability(response["answers"].get(q)) is not None for q in questions):
                api_errors += 1
                print(f"[{n}/{len(todo)}] no usable answer (all refused or malformed) {item['item_id']}; not cached")
                continue
            row = {
                "input_hash": h,
                "item_id": item["item_id"],
                "model": tcfg["model"],
                "prompt_version": tcfg["prompt_version"],
                "topics_version": topics["version"],
                "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "response": response,
            }
            append_jsonl(args.cache, row)
            cache[h] = row
            cost += float((response.get("usage") or {}).get("cost") or 0)
            out = derive_output(item, inp, row, topics, tcfg["threshold"], tcfg["max_topics"])
            shown = ", ".join(f"{t} {out['probs'][t]:.2f}" for t in out["topics"])
            print(f"[{n}/{len(todo)}] {out['status']:8} {item['source_id']:20} {item['title'][:50]:50}  {shown}")

    outputs = [derive_output(item, inp, cache[h], topics, tcfg["threshold"], tcfg["max_topics"])
               for item, inp, _, h in jobs if h in cache]
    write_jsonl(args.out, outputs)
    print_summary(outputs, len(jobs), api_errors, cost, args.out, topics)
    return 0


def print_summary(outputs: list[dict], selected: int, api_errors: int, cost: float, out_path: Path, topics: dict) -> None:
    status = Counter(o["status"] for o in outputs)
    print(f"\nwrote {len(outputs)}/{selected} items to {out_path}: {dict(status)}; "
          f"API errors this run {api_errors}; cost this run ${cost:.4f}")
    refused = sum(len(o["refused"]) for o in outputs)
    missing = sum(len(o["missing"]) for o in outputs)
    if refused or missing:
        print(f"answers refused/malformed: {refused}; missing: {missing}")
    with_topics = [o for o in outputs if o["topics"]]
    if not with_topics:
        return
    per_item = Counter(len(o["topics"]) for o in with_topics)
    below = sum(o["below_threshold"] for o in with_topics)
    print(f"topics per item: {dict(sorted(per_item.items()))}; no topic reached the threshold (top 1 used): {below}")
    counts = Counter(t for o in with_topics for t in o["topics"])
    main = Counter(o["topics"][0] for o in with_topics)
    print(f"{'topic':24} {'items':>5} {'share':>6} {'main':>5}")
    for t, c in counts.most_common():
        print(f"{t:24} {c:>5} {c / len(with_topics):>6.1%} {main[t]:>5}")
    unused = [t["id"] for t in topics["topics"] if t["id"] not in counts]
    if unused:
        print(f"unused topics: {', '.join(unused)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/decisions.yml"))
    ap.add_argument("--env-file", type=Path, default=Path(".env"), help="file with OPENROUTER_API_KEY")
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--content", type=Path, default=Path("data/content.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/topics/cache.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/topics/topics.jsonl"))
    ap.add_argument("--source", action="append", help="only this source_id (repeatable)")
    ap.add_argument("--all-items", action="store_true", help="also items without a content record (uses the feed summary)")
    ap.add_argument("--limit", type=int, help="send at most N requests this run")
    ap.add_argument("--per-source", type=int, metavar="N", help="only the first N selected items of each source (pilot sample)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent; no API calls, no files written")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
