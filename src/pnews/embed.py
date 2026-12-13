"""Text embeddings for items: title + article text with a sentence-transformers model.

Settings in config/embed.yml (model and pinned revision, task prefix, word limit, batch size).
Every item from a source in config/feeds.yml is embedded; the split decides later which ones
the models use. The text is the item's title and its article text (feed summary where there
is no article text) cut at `max_input_words`, as for the persona labeller, without the
source name.

Rerunning reuses stored vectors whose text hash and model settings are unchanged and embeds
only new or changed items.

Outputs (git-ignored, rebuildable):
    data/embeddings/<version>.npy        float32 matrix, one row per item
    data/embeddings/<version>_ids.json   row order: item_id and text hash per row
    data/embeddings/<version>_meta.json  model, revision, prefix, word limit, device, counts

Usage:
    uv run python -m pnews.embed [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from pnews.collect import load_feeds
from pnews.content import load_content, load_items
from pnews.enrich import build_input

SETTINGS = ("model", "revision", "prefix", "max_input_words", "normalize")  # change any -> re-embed all


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"version", "batch_size", "device", *SETTINGS} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return cfg


def item_text(item: dict, content_rec: dict | None, max_words: int) -> tuple[str, dict]:
    """(text to embed without the prefix, build_input info)."""
    inp = build_input(item, content_rec, max_words)
    text = inp["title"] + ("\n\n" + inp["text"] if inp["text"] else "")
    return text, inp


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_store(out_dir: Path, version: str) -> tuple[np.ndarray | None, list[dict], dict]:
    vec, ids, meta = (out_dir / f"{version}{s}" for s in (".npy", "_ids.json", "_meta.json"))
    if not (vec.exists() and ids.exists() and meta.exists()):
        return None, [], {}
    return np.load(vec), json.loads(ids.read_text()), json.loads(meta.read_text())


def reusable(store_meta: dict, cfg: dict) -> bool:
    return bool(store_meta) and all(store_meta.get(k) == cfg[k] for k in SETTINGS)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(cfg: dict, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(cfg["model"], revision=cfg["revision"], device=device)


def embed_texts(model, texts: list[str], cfg: dict) -> np.ndarray:
    """Embed in length order (similar lengths batch together), return rows in input order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    bs = cfg["batch_size"]
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        vecs = model.encode([cfg["prefix"] + texts[i] for i in idx], batch_size=bs,
                            normalize_embeddings=cfg["normalize"], convert_to_numpy=True)
        out[idx] = vecs
        done = min(start + bs, len(order))
        if done % (bs * 25) == 0 or done == len(order):
            print(f"  {done}/{len(order)}", flush=True)
    return out


def run(cfg: dict, items: list[dict], content: dict, out_dir: Path, model_factory=load_model) -> dict:
    """Embed `items` (reusing stored rows), write the store, return counts."""
    rows, texts = [], {}
    stats = {"article": 0, "summary": 0, "title_only": 0, "truncated": 0}
    for item in items:
        text, inp = item_text(item, content.get(item["item_id"]), cfg["max_input_words"])
        rows.append({"item_id": item["item_id"], "text_hash": text_hash(text)})
        texts[item["item_id"]] = text
        stats[inp["text_source"]] += 1
        stats["truncated"] += inp["truncated"]

    old_vec, old_ids, old_meta = load_store(out_dir, cfg["version"])
    old = {}
    if old_vec is not None and reusable(old_meta, cfg):
        old = {(r["item_id"], r["text_hash"]): old_vec[k] for k, r in enumerate(old_ids)}
    todo = [r for r in rows if (r["item_id"], r["text_hash"]) not in old]

    device = pick_device(cfg["device"]) if todo else old_meta.get("device", "")
    new = {}
    max_tokens_hit = old_meta.get("max_tokens_hit", 0) if old else 0
    if todo:
        model = model_factory(cfg, device)
        t0 = time.time()
        vecs = embed_texts(model, [texts[r["item_id"]] for r in todo], cfg)
        print(f"embedded {len(todo)} items in {time.time() - t0:.0f} s on {device}")
        new = {(r["item_id"], r["text_hash"]): vecs[k] for k, r in enumerate(todo)}
        tok = getattr(model, "tokenizer", None)
        if tok is not None:
            limit = model.max_seq_length
            max_tokens_hit += sum(len(tok(cfg["prefix"] + texts[r["item_id"]])["input_ids"]) > limit for r in todo)

    matrix = np.stack([new.get((r["item_id"], r["text_hash"]), old.get((r["item_id"], r["text_hash"]))) for r in rows]) \
        if rows else np.zeros((0, 0), dtype=np.float32)
    meta = {**{k: cfg[k] for k in SETTINGS}, "version": cfg["version"], "device": device,
            "dim": int(matrix.shape[1]) if rows else 0, "n_items": len(rows), "text_sources": stats,
            "max_tokens_hit": int(max_tokens_hit),
            "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{cfg['version']}.npy", matrix.astype(np.float32))
    (out_dir / f"{cfg['version']}_ids.json").write_text(json.dumps(rows))
    (out_dir / f"{cfg['version']}_meta.json").write_text(json.dumps(meta, indent=2))
    return {"n_items": len(rows), "embedded": len(todo), "reused": len(rows) - len(todo), **meta}


def load_embeddings(out_dir: Path, version: str) -> tuple[np.ndarray, dict[str, int]]:
    """(matrix, item_id -> row) for later stages."""
    vec, ids, _ = load_store(out_dir, version)
    if vec is None:
        raise FileNotFoundError(f"no embeddings {version} in {out_dir}; run `python -m pnews.embed`")
    return vec, {r["item_id"]: k for k, r in enumerate(ids)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/embed.yml"))
    ap.add_argument("--feeds", type=Path, default=Path("config/feeds.yml"))
    ap.add_argument("--items", type=Path, default=Path("data/items.jsonl"))
    ap.add_argument("--content", type=Path, default=Path("data/content.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--limit", type=int, help="only the first N items (a trial run)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sources = {f["id"] for f in load_feeds(args.feeds)}
    items = sorted((i for i in load_items(args.items) if i["source_id"] in sources), key=lambda i: i["item_id"])
    if args.limit:
        items = items[: args.limit]
    res = run(cfg, items, load_content(args.content), args.out_dir)
    print(json.dumps({k: res[k] for k in ("n_items", "embedded", "reused", "dim", "device", "text_sources",
                                         "max_tokens_hit")}, indent=2))
    print(f"wrote {args.out_dir / (cfg['version'] + '.npy')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
