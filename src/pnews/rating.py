"""Logic behind the rating form (app/rate.py): queue of test items, ratings file, shown text.

The reader rates the test items of the split (config/rating.yml) as more_like_this / neutral /
show_less. Each rating is appended to data/ratings/ratings.jsonl with a timestamp; rating an
item again appends a new row and the last one wins, so the file keeps the full history.

The form shows exactly what the persona labeller saw (source, title, article text cut at the
same word limit) and never shows persona labels, topics or model outputs. `text_hash` in each
rating is the hash of that text, so a rating can be matched to the labeller's input.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from pnews.collect import load_feeds
from pnews.content import load_content, load_items
from pnews.decisions import build_state
from pnews.enrich import append_jsonl, build_input


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"form_version", "split_file", "ratings_file", "seed", "rater", "labels", "input_config"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def build_queue(split_rows: list[dict], seed: int) -> list[str]:
    """Test item ids in a seeded random order (sorted first, so the file order does not matter)."""
    ids = sorted(r["item_id"] for r in split_rows if r["split"] == "test")
    random.Random(seed).shuffle(ids)
    return ids


def load_ratings(path: Path) -> dict[str, dict]:
    """item_id -> latest rating row."""
    out: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    out[row["item_id"]] = row
    return out


def next_unrated(queue: list[str], ratings: dict, start: int = 0) -> int | None:
    """Index of the first unrated item at or after `start`, wrapping around; None if all are rated."""
    n = len(queue)
    for k in range(n):
        i = (start + k) % n
        if queue[i] not in ratings:
            return i
    return None


def text_hash(state: str) -> str:
    return hashlib.sha256(state.encode("utf-8")).hexdigest()[:16]


def record(path: Path, cfg: dict, item_id: str, label: str, position: int, seconds: float | None, shown_hash: str,
           now: datetime | None = None) -> dict:
    if label not in cfg["labels"]:
        raise ValueError(f"unknown label {label!r}")
    row = {
        "item_id": item_id,
        "rating": label,
        "rated_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
        "position": position,
        "seconds_on_item": round(seconds, 1) if seconds is not None else None,
        "text_hash": shown_hash,
        "rater": cfg["rater"],
        "form_version": cfg["form_version"],
    }
    append_jsonl(path, row)
    return row


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<])")


def md_escape(text: str) -> str:
    """Article text is untrusted: escape Markdown so it is shown as plain text."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def safe_url(url: str | None) -> str | None:
    """Only http(s) links are shown; feed URLs are untrusted."""
    return url if isinstance(url, str) and re.match(r"https?://", url) and ")" not in url else None


def load_form_data(cfg: dict, feeds_path: Path, items_path: Path, content_path: Path) -> dict:
    """Everything the form shows, keyed by item_id: source name, title, date, url, text, state hash."""
    max_words = yaml.safe_load(Path(cfg["input_config"]).read_text(encoding="utf-8"))["max_input_words"]
    with Path(cfg["split_file"]).open(encoding="utf-8") as fh:
        split_rows = [json.loads(l) for l in fh if l.strip()]
    queue = build_queue(split_rows, cfg["seed"])
    wanted = set(queue)
    feeds = {f["id"]: f for f in load_feeds(feeds_path)}
    content = load_content(content_path)
    shown = {}
    for item in load_items(items_path):
        if item["item_id"] not in wanted:
            continue
        inp = build_input(item, content.get(item["item_id"]), max_words)
        state = build_state(feeds[item["source_id"]]["name"], inp)
        shown[item["item_id"]] = {
            "source": feeds[item["source_id"]]["name"], "title": inp["title"], "url": safe_url(item.get("url")),
            "published": (item.get("published_at") or "")[:10], "text": inp["text"],
            "text_source": inp["text_source"], "truncated": inp["truncated"], "words": inp["input_words"],
            "hash": text_hash(state),
        }
    missing = wanted - shown.keys()
    if missing:
        raise ValueError(f"{len(missing)} test items are not in {items_path}")
    return {"queue": queue, "items": shown}
