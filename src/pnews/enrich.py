"""LLM enrichment, step 1: named entities per item, via OpenRouter.

For each selected item, build the model input (title + article text, cut to
max_input_words), call the model once per distinct input, and validate the answer
in code before anything uses it:

1. Parse: JSON, tolerating code fences or text around the object.
2. Schema: {"entities": [{"name", "type", "mention"}]}, type from the closed list.
   On failure, one retry that shows the model its error; then fall back to no entities.
3. Grounding: each entity's `mention` must appear in the input text, otherwise the
   entity is dropped (and recorded in `dropped`).
4. Normalization: canonical key per entity (`entity_id`), merging case, company
   suffixes and the aliases in config/entity_aliases.yml (hand-written) and
   config/entity_fixes.yml (merges and type fixes approved in the entity review,
   written by `pnews.audit apply`; feed file only, see Output). Duplicates are merged.

Caching (reproducibility): every API answer is stored raw in data/enrichment/cache.jsonl,
keyed by a hash of (model, prompt version, settings, exact messages). A cached input is
never sent again. Steps 1-4 always re-run on the cached raw answers, so changing the
checks or the alias table needs no new API calls.

Output, rebuilt on every run from the cache, one row per selected item that has a cached
answer, keyed by `item_id`. Two files (decided with the author Dec 12), so the entity review
never changes what v1 read:
- data/enrichment/entities.jsonl: v1's entities (hand-written aliases only); read by
  pnews.graph and everything built on graph v1.
- data/enrichment/entities_fixed.jsonl: the feed's entities (v2 on): also the review fixes
  (config/entity_fixes.yml) and the boilerplate rule: with `boilerplate_min_items` set in
  config/enrich.yml, a line that appears in at least that many items of the same source (a
  browser banner, a "Recent articles" list) does not count for grounding, so an entity
  mentioned only there is dropped ("mention only in boilerplate"). `pnews.audit boilerplate`
  shows what each threshold drops.

Which items: those with a record in data/content.jsonl (any status). If an item has no
article text, its feed summary is used instead (`text_source`). --all-items also includes
items that have no content record yet. Only sources listed in config/feeds.yml are used.

API key: OPENROUTER_API_KEY, read from a .env file in the repo root (see .env.example).
A variable already set in the environment takes precedence over the file.

Usage:
    cp .env.example .env                         # once, then fill in OPENROUTER_API_KEY
    uv run python -m pnews.enrich --limit 5      # at most 5 API calls, to try it out
    uv run python -m pnews.enrich                # everything selected and not yet cached
    uv run python -m pnews.enrich --dry-run      # show what would be sent; no API calls
    uv run python -m pnews.enrich --limit 0      # only rebuild both outputs from the cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from pnews.collect import load_feeds
from pnews.content import load_content, load_items

ENTITY_TYPES = ("organization", "person", "product", "location")
USER_MARKER = "===USER==="
BOILERPLATE = "mention only in boilerplate"  # drop reason in the feed's entities
# Trailing company-form words dropped when building the entity key ("OpenAI Inc." == "OpenAI").
COMPANY_SUFFIXES = {"inc", "incorporated", "ltd", "limited", "llc", "plc", "corp", "corporation", "co", "gmbh", "ag", "sa"}


# ---------------------------------------------------------------- config / prompt / IO


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"api_url", "model", "prompt_file", "prompt_version", "temperature", "seed",
                "max_tokens", "max_input_words", "min_interval_s"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def load_prompt(path: Path) -> tuple[str, str]:
    """(system message, user template). The leading <!-- --> comment is documentation, not prompt."""
    raw = path.read_text(encoding="utf-8")
    raw = re.sub(r"\A\s*<!--.*?-->\s*", "", raw, flags=re.S)
    if raw.count(USER_MARKER) != 1:
        raise ValueError(f"{path}: expected exactly one {USER_MARKER} line")
    system, user = raw.split(USER_MARKER)
    return system.strip(), user.strip()


def load_aliases(*paths: Path) -> dict[str, str]:
    """alias -> canonical name, compared after basic normalization. Later files win."""
    out = {}
    for path in paths:
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for canonical, aliases in (data.get("aliases") or {}).items():
            for alias in [canonical, *(aliases or [])]:
                out[_basic_norm(alias)] = canonical
    return out


def load_type_fixes(path: Path) -> dict[str, str]:
    """normalized canonical name -> entity type, from the `types:` section of entity_fixes.yml."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fixes = {}
    for name, etype in (data.get("types") or {}).items():
        if etype not in ENTITY_TYPES:
            raise ValueError(f"{path}: type {etype!r} for {name!r} is not one of {list(ENTITY_TYPES)}")
        fixes[_basic_norm(name)] = etype
    return fixes


def load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    cache[row["input_hash"]] = row
    return cache


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------- model input


def pick_text(item: dict, content_rec: dict | None) -> tuple[str, str]:
    """The item's text as stored (line breaks kept) and where it came from."""
    if content_rec and content_rec.get("text"):
        return content_rec["text"], "article"
    if item.get("summary"):
        return item["summary"], "summary"
    return "", "title_only"


def build_input(item: dict, content_rec: dict | None, max_words: int) -> dict:
    """Pick the text to send and cut it to max_words. Whitespace is collapsed; the grounding
    check runs against exactly this text (plus the title)."""
    text, source = pick_text(item, content_rec)
    words = text.split()
    return {
        "title": " ".join(item["title"].split()),
        "text": " ".join(words[:max_words]),
        "text_source": source,
        "input_words": min(len(words), max_words),
        "truncated": len(words) > max_words,
    }


def render_user(template: str, source_name: str, title: str, text: str) -> str:
    # str.replace, not str.format: article text may contain braces.
    return template.replace("{source_name}", source_name).replace("{title}", title).replace("{text}", text)


def input_hash(cfg: dict, messages: list[dict]) -> str:
    key = {
        "model": cfg["model"],
        "prompt_version": cfg["prompt_version"],
        "temperature": cfg["temperature"],
        "seed": cfg["seed"],
        "max_tokens": cfg["max_tokens"],
        "json_mode": bool(cfg.get("json_mode")),
        "reasoning": cfg.get("reasoning"),
        "routing": cfg.get("routing"),
        "messages": messages,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- API


def get_api_key(env_file: Path) -> str | None:
    """OPENROUTER_API_KEY from the environment, else from env_file (.env). Never logged or stored."""
    load_dotenv(env_file, override=False)
    return os.environ.get("OPENROUTER_API_KEY") or None


class RateLimiter:
    def __init__(self, min_interval: float, clock=time.monotonic, sleep=time.sleep) -> None:
        self.min_interval, self.clock, self.sleep = min_interval, clock, sleep
        self.last: float | None = None

    def wait(self) -> None:
        if self.last is not None:
            remaining = self.min_interval - (self.clock() - self.last)
            if remaining > 0:
                self.sleep(remaining)
        self.last = self.clock()


class ApiError(RuntimeError):
    pass


def call_openrouter(cfg: dict, messages: list[dict], api_key: str, limiter: RateLimiter) -> dict:
    """One chat completion. Retries rate limits (429) and server errors with backoff.
    Returns {"content", "model", "provider", "usage"}. Raises ApiError when it gives up."""
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg["temperature"],
        "seed": cfg["seed"],
        "max_tokens": cfg["max_tokens"],
    }
    if cfg.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    if cfg.get("reasoning"):
        payload["reasoning"] = cfg["reasoning"]
    if cfg.get("routing"):
        payload["provider"] = cfg["routing"]  # OpenRouter provider preferences
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "pnews course project",
    }
    retries = cfg.get("max_rate_limit_retries", 5)
    for attempt in range(retries + 1):
        limiter.wait()
        req = urllib.request.Request(cfg["api_url"], data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.get("request_timeout_s", 120)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 429 or exc.code >= 500:
                if attempt < retries:
                    _backoff(limiter, attempt, exc.headers.get("Retry-After"))
                    continue
            raise ApiError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                _backoff(limiter, attempt, None)
                continue
            raise ApiError(f"network error: {exc}") from exc

        # OpenRouter can answer 200 with an error object (e.g. upstream rate limit).
        if "error" in data:
            code = (data["error"] or {}).get("code")
            if code in (429, 502, 503) and attempt < retries:
                _backoff(limiter, attempt, None)
                continue
            raise ApiError(f"API error: {json.dumps(data['error'])[:300]}")
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ApiError(f"unexpected response shape: {json.dumps(data)[:300]}") from exc
        return {
            "content": content,
            "finish_reason": choice.get("finish_reason"),  # "length" = cut off at max_tokens
            "model": data.get("model"),
            "provider": data.get("provider"),
            "usage": data.get("usage"),
        }
    raise ApiError("gave up after retries")


def _backoff(limiter: RateLimiter, attempt: int, retry_after: str | None) -> None:
    try:
        delay = float(retry_after) if retry_after else 0.0
    except ValueError:
        delay = 0.0
    delay = max(delay, 10 * 2**attempt)  # 10, 20, 40, ... seconds
    print(f"    rate limited or server error; waiting {delay:.0f}s")
    limiter.sleep(delay)


# ---------------------------------------------------------------- validation


def parse_json(raw: str) -> dict:
    """The JSON object in the answer. Tolerates ```json fences and text around the object."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the answer")
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("top level is not a JSON object")
    return obj


def schema_errors(obj: dict) -> list[str]:
    errors = []
    ents = obj.get("entities")
    if not isinstance(ents, list):
        return ['"entities" must be a list']
    for i, e in enumerate(ents):
        if not isinstance(e, dict):
            errors.append(f"entities[{i}] is not an object")
            continue
        for key in ("name", "type", "mention"):
            if not isinstance(e.get(key), str) or not e[key].strip():
                errors.append(f"entities[{i}].{key} must be a non-empty string")
        if isinstance(e.get("type"), str) and e["type"] not in ENTITY_TYPES:
            errors.append(f"entities[{i}].type {e['type']!r} is not one of {list(ENTITY_TYPES)}")
    return errors


def check_answer(raw: str) -> tuple[list[dict] | None, list[str]]:
    """(entities, []) if the answer parses and matches the schema, else (None, errors)."""
    try:
        obj = parse_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, [f"invalid JSON: {exc}"]
    errors = schema_errors(obj)
    return (None, errors) if errors else (obj["entities"], [])


# Typographic dashes and quotes -> ASCII. OpenAI writes "GPT-5.5" with a non-breaking
# hyphen (U+2011) while models often answer with "-"; both must give the same key.
_PUNCT_MAP = str.maketrans({
    **{c: "-" for c in "‐‑‒–—―−﹘﹣－"},
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def _fold(s: str) -> str:
    """Case-, width-, dash- and whitespace-insensitive form for matching."""
    s = unicodedata.normalize("NFKC", s).casefold().translate(_PUNCT_MAP)
    return " ".join(s.split())


def _basic_norm(name: str) -> str:
    """Key form of a name: folded, commas dropped, periods dropped except inside numbers
    ("U.S." -> "us", "Node.js" -> "nodejs", but "GPT-5.5" keeps "5.5")."""
    s = _fold(name).replace(",", "")
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", "", s)
    return " ".join(s.split())


def entity_key(etype: str, name: str, aliases: dict[str, str]) -> tuple[str, str]:
    """(entity_id, canonical name). entity_id = "<type>:<normalized name>"."""
    canonical = aliases.get(_basic_norm(name), name.strip())
    norm = _basic_norm(canonical)
    if etype == "organization":
        words = norm.split()
        while len(words) > 1 and words[-1] in COMPANY_SUFFIXES:
            words.pop()
        norm = " ".join(words)
    return f"{etype}:{norm}", canonical


def mention_in_text(mention: str, folded_text: str) -> bool:
    """Whole-word, case-insensitive match, so "US" does not match inside "status"."""
    m = _fold(mention)
    return bool(m) and re.search(rf"(?<!\w){re.escape(m)}(?!\w)", folded_text) is not None


def line_key(line: str) -> str:
    return " ".join(line.split())


def boilerplate_lines(texts: dict[str, list[str]], min_items: int) -> dict[str, set[str]]:
    """source_id -> the lines (whitespace collapsed) that appear in at least `min_items` of that
    source's texts: page furniture that the text extraction kept, such as a site's browser banner
    or a "Recent articles" list. Each text counts a line once."""
    out = {}
    for source, docs in texts.items():
        counts = Counter(k for doc in docs for k in {line_key(l) for l in doc.splitlines()} if k)
        lines = {k for k, n in counts.items() if n >= min_items}
        if lines:
            out[source] = lines
    return out


def strip_boilerplate(raw: str, lines: set[str], max_words: int) -> str:
    """The model input (first max_words words, whitespace collapsed) without the boilerplate
    lines. Their words still count toward the cut, so nothing past the original input is added."""
    out, used = [], 0
    for line in raw.splitlines():
        if used >= max_words:
            break
        words = line.split()
        take = words[: max_words - used]
        used += len(take)
        if line_key(line) not in lines:
            out.extend(take)
    return " ".join(out)


def ground_and_normalize(entities: list[dict], title: str, text: str, aliases: dict[str, str],
                         type_fixes: dict[str, str] | None = None,
                         grounding_text: str | None = None) -> tuple[list[dict], list[dict]]:
    """Keep entities whose mention is in the input; give each an entity_id; merge duplicates.
    `type_fixes` (normalized canonical name -> type) overrides the model's type. With
    `grounding_text` (the input without its boilerplate lines), the mention must be in that text
    or the title; a mention found only in the boilerplate is dropped with its own reason."""
    haystack = _fold(f"{title} {text}")
    strict = _fold(f"{title} {grounding_text}") if grounding_text is not None else haystack
    kept, dropped, seen = [], [], set()
    for e in entities:
        name, etype, mention = e["name"].strip(), e["type"], e["mention"].strip()
        if not mention_in_text(mention, strict):
            reason = BOILERPLATE if mention_in_text(mention, haystack) else "mention not in input"
            dropped.append({"name": name, "type": etype, "mention": mention, "reason": reason})
            continue
        if type_fixes:
            etype = type_fixes.get(_basic_norm(aliases.get(_basic_norm(name), name)), etype)
        eid, canonical = entity_key(etype, name, aliases)
        if eid in seen:
            continue  # same entity listed twice (or two aliases of it)
        seen.add(eid)
        kept.append({"entity_id": eid, "name": canonical, "type": etype, "mention": mention})
    return kept, dropped


# ---------------------------------------------------------------- per item


def request_with_retry(cfg: dict, messages: list[dict], call) -> list[dict]:
    """First call; if the answer fails parse/schema, one retry showing the errors. Returns attempt records."""
    first = call(messages)
    attempts = [{**first, "retry": False}]
    _, errors = check_answer(first["content"])
    if errors:
        retry_msgs = messages + [
            {"role": "assistant", "content": first["content"]},
            {"role": "user", "content": "Your answer was not valid: " + "; ".join(errors[:5])
             + ". Reply again with JSON only, in the required shape."},
        ]
        attempts.append({**call(retry_msgs), "retry": True})
    return attempts


def derive_output(item: dict, inp: dict, row: dict, aliases: dict[str, str], type_fixes: dict[str, str] | None = None) -> dict:
    """Validated output for one item from its cache row (no API calls)."""
    out = {
        "item_id": item["item_id"],
        "source_id": item["source_id"],
        "status": "fallback",
        "entities": [],
        "dropped": [],
        "errors": [],
        "attempt_used": None,
        "text_source": inp["text_source"],
        "input_words": inp["input_words"],
        "truncated": inp["truncated"],
        "input_hash": row["input_hash"],
        "model": row["model"],
        "prompt_version": row["prompt_version"],
    }
    for n, attempt in enumerate(row["attempts"], 1):
        entities, errors = check_answer(attempt["content"])
        if attempt.get("finish_reason") == "length":
            errors = [*errors, "answer cut off at max_tokens (finish_reason=length)"]
        if entities is None:
            out["errors"].append({"attempt": n, "errors": errors})
            continue
        kept, dropped = ground_and_normalize(entities, inp["title"], inp["text"], aliases, type_fixes,
                                             inp.get("grounding_text"))
        out.update(status="ok", entities=kept, dropped=dropped, attempt_used=n)
        break
    return out


def make_jobs(cfg: dict, items: list[dict], content: dict[str, dict], feeds: dict[str, dict]) -> list[tuple]:
    """(item, input, messages, cache key, stored text) per item."""
    system, user_tpl = load_prompt(Path(cfg["prompt_file"]))
    jobs = []
    for item in items:
        rec = content.get(item["item_id"])
        inp = build_input(item, rec, cfg["max_input_words"])
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": render_user(user_tpl, feeds[item["source_id"]]["name"], inp["title"], inp["text"])},
        ]
        jobs.append((item, inp, messages, input_hash(cfg, messages), pick_text(item, rec)[0]))
    return jobs


def fixed_outputs(jobs: list[tuple], cache: dict[str, dict], aliases: dict[str, str], type_fixes: dict[str, str],
                  min_items: int | None, max_words: int, fixes_file: bool = False) -> list[dict]:
    """The feed's entities (v2 on): the entity review's fixes (`aliases` and `type_fixes` include
    them; `fixes_file` records that they were there) and, when `min_items` is set, the boilerplate
    rule (lines in at least that many items of the same source don't count for grounding).
    Same cache, no API calls."""
    texts: dict[str, list[str]] = defaultdict(list)
    for item, *_, raw in jobs:
        texts[item["source_id"]].append(raw)
    lines = boilerplate_lines(texts, min_items) if min_items else {}
    out = []
    for item, inp, _, h, raw in jobs:
        if h not in cache:
            continue
        if item["source_id"] in lines:
            inp = {**inp, "grounding_text": strip_boilerplate(raw, lines[item["source_id"]], max_words)}
        out.append({**derive_output(item, inp, cache[h], aliases, type_fixes), "boilerplate_min_items": min_items,
                    "review_fixes": fixes_file})
    return out


# ---------------------------------------------------------------- run


def run(args) -> int:
    cfg = load_config(args.config)
    # v1's entities (entities.jsonl): the hand-written aliases only, as results_v1 read them. The
    # review fixes and the boilerplate rule go only into the feed's file (decided with the author Dec 12).
    aliases = load_aliases(args.aliases)
    fixed_aliases = load_aliases(args.aliases, args.fixes)
    type_fixes = load_type_fixes(args.fixes)
    fixed_out = args.fixed_out or args.out.with_name(f"{args.out.stem}_fixed{args.out.suffix}")
    feeds = {f["id"]: f for f in load_feeds(args.feeds)}
    if args.source:
        unknown = sorted(set(args.source) - feeds.keys())
        if unknown:
            raise SystemExit(f"--source not in {args.feeds}: {', '.join(unknown)}")
    sources = set(args.source) if args.source else set(feeds)

    content = load_content(args.content)
    items = [i for i in load_items(args.items)
             if i["source_id"] in sources and (args.all_items or i["item_id"] in content)]

    # Build every input first; the hash decides what is already cached.
    jobs = make_jobs(cfg, items, content, feeds)

    cache = load_cache(args.cache)
    todo = [j for j in jobs if j[3] not in cache]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(jobs)} items selected, {len(jobs) - len([j for j in jobs if j[3] not in cache])} cached, {len(todo)} to send")

    if args.dry_run:
        for item, inp, messages, h, _ in todo[:3]:
            print(f"\n--- {item['item_id']} ({item['source_id']}, {inp['text_source']}, {inp['input_words']} words)")
            print(messages[1]["content"][:800])
        return 0

    api_errors = 0
    if todo:
        api_key = get_api_key(args.env_file)
        if not api_key:
            raise SystemExit(f"OPENROUTER_API_KEY is not set: add it to {args.env_file} (see .env.example)")
        limiter = RateLimiter(cfg["min_interval_s"])
        call = lambda msgs: call_openrouter(cfg, msgs, api_key, limiter)  # noqa: E731
        for n, (item, inp, messages, h, _) in enumerate(todo, 1):
            try:
                attempts = request_with_retry(cfg, messages, call)
            except ApiError as exc:
                api_errors += 1
                print(f"[{n}/{len(todo)}] API error {item['item_id']}: {exc}")
                continue  # not cached; the next run tries again
            row = {
                "input_hash": h,
                "item_id": item["item_id"],
                "model": cfg["model"],
                "prompt_version": cfg["prompt_version"],
                "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "attempts": attempts,
            }
            append_jsonl(args.cache, row)
            cache[h] = row
            out = derive_output(item, inp, row, aliases)
            print(f"[{n}/{len(todo)}] {out['status']:8} {len(out['entities']):>3} entities"
                  f" ({len(out['dropped'])} dropped)  {item['source_id']:18} {item['title'][:60]}")

    outputs = [derive_output(item, inp, cache[h], aliases) for item, inp, _, h, _ in jobs if h in cache]
    write_jsonl(args.out, outputs)
    print_summary(outputs, len(jobs), api_errors, args.out)
    fixed = fixed_outputs(jobs, cache, fixed_aliases, type_fixes, cfg.get("boilerplate_min_items"), cfg["max_input_words"],
                          fixes_file=args.fixes.exists())
    write_jsonl(fixed_out, fixed)
    print(f"feed's entities (review fixes: {'yes' if args.fixes.exists() else 'none yet'}; "
          f"boilerplate rule: {cfg.get('boilerplate_min_items') or 'off'}):")
    print_summary(fixed, len(jobs), api_errors, fixed_out)
    return 0


def print_summary(outputs: list[dict], selected: int, api_errors: int, out_path: Path) -> None:
    status = Counter(o["status"] for o in outputs)
    types = Counter(e["type"] for o in outputs for e in o["entities"])
    reasons = Counter(d["reason"] for o in outputs for d in o["dropped"])
    retried = sum(1 for o in outputs if o["attempt_used"] == 2)
    cut_off = sum(1 for o in outputs for e in o["errors"] if any("finish_reason=length" in x for x in e["errors"]))
    distinct = len({e["entity_id"] for o in outputs for e in o["entities"]})
    print(f"\nwrote {len(outputs)}/{selected} items to {out_path}: {dict(status)}; retried {retried}; "
          f"cut off at max_tokens {cut_off}; API errors this run {api_errors}")
    print(f"entities kept: {sum(types.values())} ({distinct} distinct) {dict(types)}; dropped: {sum(reasons.values())} {dict(reasons)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/enrich.yml"))
    ap.add_argument("--env-file", type=Path, default=Path(".env"), help="file with OPENROUTER_API_KEY")
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--aliases", type=Path, default=Path("config/entity_aliases.yml"))
    ap.add_argument("--fixes", type=Path, default=Path("config/entity_fixes.yml"),
                    help="merges and type fixes from the entity review (pnews.audit apply)")
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--content", type=Path, default=Path("data/content.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/enrichment/cache.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/enrichment/entities.jsonl"),
                    help="v1's entities: hand-written aliases only")
    ap.add_argument("--fixed-out", type=Path, default=None,
                    help="the feed's entities, with the review fixes and the boilerplate rule (default: <out>_fixed.jsonl)")
    ap.add_argument("--source", action="append", help="only this source_id (repeatable)")
    ap.add_argument("--all-items", action="store_true", help="also items without a content record (uses the feed summary)")
    ap.add_argument("--limit", type=int, help="send at most N items to the API this run (0: only rebuild the outputs)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent; no API calls, no files written")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
