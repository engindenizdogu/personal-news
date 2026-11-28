"""Train / validation / test split: per-source cap, then a time split within each source.

Steps (settings in config/split.yml):
1. Freeze: keep items collected (`first_seen_at`) up to `freeze_at`.
2. Cap: keep the most recent `cap_per_source` items of each source by `published_at`.
3. Split within each source by `published_at`, oldest first: train, then validation, then
   test (the newest `fractions.test` of the source). Ties are broken by item_id, so the split
   is deterministic and needs no seed.

Why per source: sources cover very different periods (OpenAI the whole year, most news feeds
only the last weeks), so one global cutoff would put almost all news items in test. Limitation:
across sources, a training item can be newer than a test item.

Labels are never read here: the split depends only on dates and sources.

Outputs:
    data/splits/<version>.jsonl          one row per kept item: item_id, source_id, published_at, split
    report/tables/<version>_stats.md     items per source and split; persona label counts per split

Usage:
    uv run python -m pnews.split
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from pnews.collect import load_feeds
from pnews.content import load_items
from pnews.enrich import write_jsonl

SPLITS = ("train", "validation", "test")


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"version", "freeze_at", "cap_per_source", "fractions"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    fr = cfg["fractions"]
    if not (0 < fr["validation"] < 1 and 0 < fr["test"] < 1 and fr["validation"] + fr["test"] < 1):
        raise ValueError(f"{path}: fractions must be in (0, 1) and sum to less than 1")
    return cfg


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _round(x: float) -> int:
    return math.floor(x + 0.5)  # half up, not Python's half-to-even


def split_counts(n: int, val_frac: float, test_frac: float) -> tuple[int, int, int]:
    """(train, validation, test) for a source with n items; train keeps at least one item."""
    test = min(_round(n * test_frac), n - 1) if n > 1 else 0
    val = min(_round(n * val_frac), n - 1 - test) if n > 2 else 0
    return n - val - test, val, test


def make_split(items: list[dict], cfg: dict) -> list[dict]:
    freeze = _ts(cfg["freeze_at"])
    by_src: dict[str, list[dict]] = defaultdict(list)
    for i in items:
        if _ts(i["first_seen_at"]) <= freeze:
            by_src[i["source_id"]].append(i)
    rows = []
    for src in sorted(by_src):
        newest_first = sorted(by_src[src], key=lambda i: (i["published_at"], i["item_id"]), reverse=True)
        kept = sorted(newest_first[: cfg["cap_per_source"]], key=lambda i: (i["published_at"], i["item_id"]))
        n_train, n_val, _ = split_counts(len(kept), cfg["fractions"]["validation"], cfg["fractions"]["test"])
        for k, i in enumerate(kept):
            split = "train" if k < n_train else "validation" if k < n_train + n_val else "test"
            rows.append({"item_id": i["item_id"], "source_id": src, "published_at": i["published_at"], "split": split})
    return rows


def stats_table(rows: list[dict], cfg: dict, n_frozen: int, labels: dict[str, str] | None) -> str:
    per = defaultdict(Counter)
    for r in rows:
        per[r["source_id"]][r["split"]] += 1
    tot = Counter(r["split"] for r in rows)
    lines = [f"# Split {cfg['version']}", "",
             f"Frozen at {cfg['freeze_at']}: {n_frozen} items; most recent {cfg['cap_per_source']} per source → "
             f"{len(rows)} items. Within each source by publish time: train {tot['train']}, validation "
             f"{tot['validation']}, test {tot['test']}.", "",
             "| source | train | validation | test | total | test from |", "|---|---:|---:|---:|---:|---|"]
    first_test = {}
    for r in rows:
        if r["split"] == "test":
            first_test.setdefault(r["source_id"], r["published_at"][:10])
    for s in sorted(per, key=lambda s: -sum(per[s].values())):
        c = per[s]
        lines.append(f"| {s} | {c['train']} | {c['validation']} | {c['test']} | {sum(c.values())} | {first_test.get(s, '—')} |")
    if labels:
        lines += ["", "Persona labels per split (counts only):", "",
                  "| split | more_like_this | neutral | show_less | more_like_this share |", "|---|---:|---:|---:|---:|"]
        for sp in SPLITS:
            c = Counter(labels.get(r["item_id"]) for r in rows if r["split"] == sp)
            n = sum(c.values())
            lines.append(f"| {sp} | {c['more_like_this']} | {c['neutral']} | {c['show_less']} | "
                         f"{c['more_like_this'] / n:.1%} |" if n else f"| {sp} | 0 | 0 | 0 | — |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/split.yml"))
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels/persona_labels.jsonl"),
                    help="only for the label counts in the stats table; the split never uses labels")
    ap.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sources = {f["id"] for f in load_feeds(args.feeds)}
    items = [i for i in load_items(args.items) if i["source_id"] in sources]
    rows = make_split(items, cfg)
    out = args.out_dir / f"{cfg['version']}.jsonl"
    write_jsonl(out, rows)
    labels = None
    if args.labels.exists():
        with args.labels.open(encoding="utf-8") as fh:
            labels = {r["item_id"]: r["label"] for r in map(json.loads, fh) if r.get("label")}
    n_frozen = sum(_ts(i["first_seen_at"]) <= _ts(cfg["freeze_at"]) for i in items)
    table = stats_table(rows, cfg, n_frozen, labels)
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / f"{cfg['version']}_stats.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {out} and {args.tables / (cfg['version'] + '_stats.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
