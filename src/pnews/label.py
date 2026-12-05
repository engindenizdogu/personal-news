"""Persona labels with a decision model: more_like_this / neutral / show_less per item.

For each selected item, one request to the decision model (config/decisions.yml, `labels`)
with the article as `state` and one `choice` question ("rating"). The question's
instructions hold the reader's persona (prompts/persona_v1.md, written by the reader before
any labels); the choices and their descriptions come from prompts/label_question_v1.md.
The model returns a probability for each label; the label is the most likely one.

These labels train and validate the models. They are never item features, and the test
set is scored on the reader's own ratings, not on these (see PROJECT_PLAN.md).

Input: the same as pnews.topics and pnews.enrich (source, title and article text cut to
max_input_words; the feed summary where there is no article text). Only items collected up to
the split's `freeze_at` (config/split.yml) are labelled: items collected after the freeze get
labels from the reader only, never from the persona (decided Dec 5). The per-source cap is
applied later, when the split is built.

Caching: every usable response is stored raw in data/labels/cache.jsonl, keyed by a hash of
(model, prompt version, persona version, state, question). The persona text is part of the
question, so editing it changes the key. A cached input is never sent again; a refused or
malformed answer is not cached, so the next run asks again.

Output: data/labels/persona_labels.jsonl, rebuilt on every run: `label`, `probs` (all three
labels), `confidence`.

Usage:
    uv run python -m pnews.label --dry-run          # show the first request; no API calls
    uv run python -m pnews.label --limit 1          # one request, to check it works and its cost
    uv run python -m pnews.label --per-source 3     # pilot: first 3 selected items of each source
    uv run python -m pnews.label                    # everything selected and not yet cached
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from pnews.decisions import build_state, call_decisions, select_items
from pnews.enrich import ApiError, RateLimiter, append_jsonl, build_input, get_api_key, load_cache, write_jsonl

QUESTION_KEY = "rating"
CRITERIA_MARKER = "===CRITERIA==="
COMMENT = re.compile(r"\A\s*<!--.*?-->\s*", re.S)


# ---------------------------------------------------------------- config / prompt


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"api_url", "max_input_words", "min_interval_s", "labels"} - cfg.keys()
    missing |= {f"labels.{k}" for k in ("model", "persona_file", "persona_version", "prompt_file", "prompt_version")
                if k not in (cfg.get("labels") or {})}
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def load_persona(path: Path) -> str:
    text = COMMENT.sub("", path.read_text(encoding="utf-8")).strip()
    if not text:
        raise ValueError(f"{path}: empty persona")
    return text


def load_question(path: Path, persona: str) -> dict:
    """The `choice` question: instructions with the persona filled in, criteria {label: description}."""
    raw = COMMENT.sub("", path.read_text(encoding="utf-8"))
    if raw.count(CRITERIA_MARKER) != 1 or "{persona}" not in raw:
        raise ValueError(f"{path}: needs one {CRITERIA_MARKER} line and a {{persona}} placeholder")
    instructions, criteria_block = raw.split(CRITERIA_MARKER)
    criteria = {}
    for line in criteria_block.strip().splitlines():
        key, sep, desc = line.partition(":")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_]*", key.strip()) or not desc.strip():
            raise ValueError(f"{path}: criteria line {line!r} is not 'key: description'")
        criteria[key.strip()] = desc.strip()
    if len(criteria) < 2:
        raise ValueError(f"{path}: needs at least two criteria")
    return {"type": "choice", "instructions": instructions.strip().replace("{persona}", persona), "criteria": criteria}


def input_hash(model: str, prompt_version: str, persona_version: str, state: str, question: dict) -> str:
    key = {"model": model, "prompt_version": prompt_version, "persona_version": persona_version,
           "state": state, "question": question}
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


# ---------------------------------------------------------------- answer


def parse_choice(answer, labels: list[str]) -> tuple[str, dict[str, float] | None, float | None] | None:
    """(label, probabilities or None, confidence or None) from a choice answer; None if refused or
    malformed. Probabilities, when given, must cover only known labels with values in [0, 1]."""
    if not isinstance(answer, dict) or answer.get("type") != "choice" or answer.get("choice") not in labels:
        return None
    probs = answer.get("probabilities")
    if probs is not None:
        if not isinstance(probs, dict) or set(probs) - set(labels) or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in probs.values()):
            return None
        probs = {k: float(probs.get(k, 0.0)) for k in labels}
    conf = answer.get("confidence")
    conf = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else None
    return answer["choice"], probs, conf


def derive_output(item: dict, inp: dict, row: dict, labels: list[str]) -> dict:
    parsed = parse_choice(row["response"]["answers"].get(QUESTION_KEY), labels)
    label, probs, conf = parsed if parsed else (None, None, None)
    return {
        "item_id": item["item_id"],
        "source_id": item["source_id"],
        "status": "ok" if parsed else "invalid",
        "label": label,
        "probs": {k: round(v, 4) for k, v in probs.items()} if probs else None,
        "confidence": round(conf, 4) if conf is not None else None,
        "text_source": inp["text_source"],
        "input_words": inp["input_words"],
        "truncated": inp["truncated"],
        "input_hash": row["input_hash"],
        "model": row["model"],
        "prompt_version": row["prompt_version"],
        "persona_version": row["persona_version"],
    }


# ---------------------------------------------------------------- run


def run(args) -> int:
    cfg = load_config(args.config)
    lcfg = cfg["labels"]
    question = load_question(Path(lcfg["prompt_file"]), load_persona(Path(lcfg["persona_file"])))
    labels = list(question["criteria"])
    feeds, items, content = select_items(args)
    freeze = _ts(yaml.safe_load(args.split_config.read_text(encoding="utf-8"))["freeze_at"])
    after = [i for i in items if _ts(i["first_seen_at"]) > freeze]
    items = [i for i in items if _ts(i["first_seen_at"]) <= freeze]
    if after:
        print(f"{len(after)} items collected after the freeze ({freeze.isoformat()}) skipped: no persona labels for them")

    jobs = []
    for item in items:
        inp = build_input(item, content.get(item["item_id"]), cfg["max_input_words"])
        state = build_state(feeds[item["source_id"]]["name"], inp)
        h = input_hash(lcfg["model"], lcfg["prompt_version"], lcfg["persona_version"], state, question)
        jobs.append((item, inp, state, h))

    cache = load_cache(args.cache)
    todo = [j for j in jobs if j[3] not in cache]
    cached = len(jobs) - len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(jobs)} items selected, {cached} cached, {len(todo)} to send; model {lcfg['model']}, "
          f"persona {lcfg['persona_version']}, labels {labels}")

    if args.dry_run:
        for item, inp, state, _ in todo[:1]:
            print(f"\n--- {item['item_id']} ({item['source_id']}, {inp['text_source']}, {inp['input_words']} words)")
            print("state:", state[:400])
            print("question:", json.dumps({QUESTION_KEY: question}, ensure_ascii=False, indent=1)[:2000])
        return 0

    api_errors, cost = 0, 0.0
    if todo:
        api_key = get_api_key(args.env_file)
        if not api_key:
            raise SystemExit(f"OPENROUTER_API_KEY is not set: add it to {args.env_file} (see .env.example)")
        limiter = RateLimiter(cfg["min_interval_s"])
        for n, (item, inp, state, h) in enumerate(todo, 1):
            try:
                response = call_decisions(cfg, lcfg["model"], state, {QUESTION_KEY: question}, api_key, limiter)
            except ApiError as exc:
                api_errors += 1
                print(f"[{n}/{len(todo)}] API error {item['item_id']}: {exc}")
                continue  # not cached; the next run tries again
            if parse_choice(response["answers"].get(QUESTION_KEY), labels) is None:
                api_errors += 1
                print(f"[{n}/{len(todo)}] no usable answer {item['item_id']}: "
                      f"{json.dumps(response['answers'].get(QUESTION_KEY))[:150]}; not cached")
                continue
            row = {
                "input_hash": h,
                "item_id": item["item_id"],
                "model": lcfg["model"],
                "prompt_version": lcfg["prompt_version"],
                "persona_version": lcfg["persona_version"],
                "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "response": response,
            }
            append_jsonl(args.cache, row)
            cache[h] = row
            cost += float((response.get("usage") or {}).get("cost") or 0)
            out = derive_output(item, inp, row, labels)
            p = f" {out['probs'][out['label']]:.2f}" if out["probs"] else ""
            print(f"[{n}/{len(todo)}] {out['label']:14}{p}  {item['source_id']:20} {item['title'][:60]}")

    outputs = [derive_output(item, inp, cache[h], labels) for item, inp, _, h in jobs if h in cache]
    write_jsonl(args.out, outputs)
    print_summary(outputs, len(jobs), api_errors, cost, args.out, labels)
    return 0


def print_summary(outputs: list[dict], selected: int, api_errors: int, cost: float, out_path: Path,
                  labels: list[str]) -> None:
    ok = [o for o in outputs if o["status"] == "ok"]
    print(f"\nwrote {len(outputs)}/{selected} items to {out_path}; API errors / unusable answers this run "
          f"{api_errors}; cost this run ${cost:.4f}")
    if not ok:
        return
    dist = Counter(o["label"] for o in ok)
    print("labels: " + ", ".join(f"{k} {dist[k]} ({dist[k] / len(ok):.0%})" for k in labels))
    confs = [o["probs"][o["label"]] for o in ok if o["probs"]]
    if confs:
        low = sum(c < 0.5 for c in confs)
        print(f"probability of the chosen label: mean {sum(confs) / len(confs):.2f}; below 0.5: {low}")
    by_src: dict[str, Counter] = defaultdict(Counter)
    for o in ok:
        by_src[o["source_id"]][o["label"]] += 1
    print(f"{'source':22} " + " ".join(f"{k:>14}" for k in labels))
    for s in sorted(by_src, key=lambda s: -sum(by_src[s].values())):
        print(f"{s:22} " + " ".join(f"{by_src[s][k]:>14}" for k in labels))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/decisions.yml"))
    ap.add_argument("--env-file", type=Path, default=Path(".env"), help="file with OPENROUTER_API_KEY")
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--content", type=Path, default=Path("data/content.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/labels/cache.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/labels/persona_labels.jsonl"))
    ap.add_argument("--split-config", type=Path, default=Path("config/split.yml"),
                    help="its freeze_at: items collected later are not labelled")
    ap.add_argument("--source", action="append", help="only this source_id (repeatable)")
    ap.add_argument("--all-items", action="store_true", help="also items without a content record (uses the feed summary)")
    ap.add_argument("--limit", type=int, help="send at most N requests this run")
    ap.add_argument("--per-source", type=int, metavar="N", help="only the first N selected items of each source (pilot sample)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent; no API calls, no files written")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
