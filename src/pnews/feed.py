"""Feed app logic (experimental extension in PROJECT_PLAN.md): new items ranked by the live
versions, the reader's ratings, and retraining. The Streamlit page is app/feed.py.

Concepts
    version   a frozen recipe: a model from config/models.yml with its parameters, a label
              snapshot (labels.jsonl: item, label, train or validation, reader or persona) and the
              seeds. v1 is results_v1's model the author chose (best on the reader's ratings),
              trained on the persona labels exactly as in results_v1. v2, v3, ... come from
              `train`: every model and grid point of config/models.yml (the v1 way) plus a grid
              over the weight of a reader rating, selected on the reader's validation ratings.
              The fitted model of each seed is saved when the version is created (models/, git-
              ignored) and applied to new items: flat models predict from the item's features,
              graph models run once on the current graph (v1's items plus the new items) with
              their weights fixed, so a version is one fixed model; nothing is fitted after
              creation (missing models are an error). v1 is created by the first fetch
              and must reproduce results_v1's saved predictions. Label propagation is not a
              candidate: it has no parameters to save (it stays in results_v1).
    window    the time a version is the newest. Ratings made in a window score the versions shown
              in it (test first); a later `train` uses them as training data (then train).
    feed      unrated new items (collected after freeze_at): the newest version and the previous
              one interleaved by team draft (each item credited to the version that placed it),
              with a random discovery item at fixed positions. Frozen in a snapshot until the
              next fetch or train (each ends by rebuilding it), so reloading the page never
              reshuffles it. A rating is credited to the slot that first showed the item in the
              current window, so a reshuffle by a later fetch cannot move the credit.

Labels for v2 and later, at the cutoff (the moment `train` starts): the reader's latest rating
per item (data/ratings/ratings.jsonl and the feed's feedback file), and the persona labels on
v1's items the reader has not rated, which are a fixed pool (no persona labels for new items).
Per source, the most recent `validation_fraction` of the reader's ratings is validation.

Usage (the page starts these as background jobs):
    uv run python -m pnews.feed fetch     # collect, content, entities, topics, embeddings; then a new feed
    uv run python -m pnews.feed train     # next version (all models, grid, 5 seeds; long); then a new feed
    uv run python -m pnews.feed report    # versions and per-window results -> report/tables/feed_versions.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from pnews import graph
from pnews.collect import load_feeds
from pnews.content import load_content, load_items
from pnews.enrich import append_jsonl, build_input, write_jsonl
from pnews.exclude import load_exclusions
from pnews.models.data import SPLITS, ModelData, flat_features

REPO = Path(__file__).resolve().parents[2]
POSITIVE = "more_like_this"
PATHS = {"items": Path("data/items.jsonl"), "content": Path("data/content.jsonl"),
         "entities": Path("data/enrichment/entities_fixed.jsonl"),  # the feed's entities (review fixes, boilerplate rule)
         "feeds": Path("config/feeds.yml"),
         "ratings": Path("data/ratings/ratings.jsonl"), "input_config": Path("config/decisions.yml")}


# ---------------------------------------------------------------- config and small helpers


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"models_config", "graph_config", "split_config", "results_v1", "v1_model", "v1_predictions", "versions_dir",
               "feedback_file", "shown_file", "feed_dir", "seed", "page_size", "discovery_every", "discovery_offset",
               "reader_weight", "validation_fraction", "since", "rater", "exclude_rules", "context", "labels", "graph"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    if POSITIVE not in cfg["labels"]:
        raise ValueError(f"{path}: labels must include {POSITIVE}")
    return cfg


def ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def freeze_at(cfg: dict) -> datetime:
    return ts(yaml.safe_load(Path(cfg["split_config"]).read_text(encoding="utf-8"))["freeze_at"])


def _yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- new items and the feed graph


def exclude_new(new_items: list[dict], earlier_ids: list[str], emb: np.ndarray, index: dict[str, int],
                rules: dict) -> dict[str, str]:
    """item_id -> reason for new items left out of the feed: report section pages (title rule) and
    cross-posts (cosine >= duplicate_min_cosine with an earlier item: v1's items or an earlier new item)."""
    title = re.compile(rules["report_section_title"], re.IGNORECASE)
    out: dict[str, str] = {}
    for i in new_items:
        if i["source_id"] in rules["report_section_sources"] and title.fullmatch((i.get("title") or "").strip()):
            out[i["item_id"]] = "report_section_page"
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    seen = [index[e] for e in earlier_ids if e in index]
    for i in sorted(new_items, key=lambda i: (i["first_seen_at"], i.get("published_at") or "", i["item_id"])):
        row = index[i["item_id"]]
        if i["item_id"] not in out and seen and float((x[seen] @ x[row]).max()) >= rules["duplicate_min_cosine"]:
            out[i["item_id"]] = "duplicate"
        if i["item_id"] not in out:
            seen.append(row)
    return out


def load_inputs(cfg: dict, paths: dict = PATHS) -> dict:
    """Everything the feed graph and the page need, read once."""
    from pnews.embed import load_config as load_embed_config, load_embeddings
    from pnews.topics import load_topics

    gcfg = _yaml(cfg["graph_config"])
    ecfg = load_embed_config(Path(gcfg["embed_config"]))
    emb, index = load_embeddings(Path(gcfg.get("embed_dir", "data/embeddings")), ecfg["version"])
    return {"gcfg": gcfg, "items": load_items(paths["items"]), "entities": graph.load_jsonl(paths["entities"]),
            "topics": graph.load_jsonl(Path(gcfg["topics_file"])),
            "topic_list": load_topics(Path(gcfg["topic_list"]))["topics"], "feeds": load_feeds(paths["feeds"]),
            "emb": emb, "index": index}


def build_feed_graph(cfg: dict, inputs: dict) -> tuple:
    """(forward-edge graph, node tables, new item ids, excluded new items). The graph holds v1's items
    (split_v1 minus config/exclude.yml, as graph v1) plus every new item that went through the whole
    pipeline (entities, topics, embedding) and passed the exclusion rules. No labels are read."""
    gcfg = inputs["gcfg"]
    excluded = load_exclusions(Path(gcfg["exclude_file"]) if gcfg.get("exclude_file") else None)
    split = {r["item_id"]: r["split"] for r in graph.load_jsonl(Path(gcfg["split_file"])) if r["item_id"] not in excluded}
    feed_ids = {f["id"] for f in inputs["feeds"]}
    ent_ok = {r["item_id"] for r in inputs["entities"] if r.get("status") == "ok"}
    top_ok = {r["item_id"] for r in inputs["topics"] if r.get("status") == "ok"}
    fz = freeze_at(cfg)
    candidates = [i for i in inputs["items"] if ts(i["first_seen_at"]) > fz and i["source_id"] in feed_ids
                  and i["item_id"] in ent_ok and i["item_id"] in top_ok and i["item_id"] in inputs["index"]]
    dropped = exclude_new(candidates, list(split), inputs["emb"], inputs["index"], cfg["exclude_rules"])
    new_ids = [i["item_id"] for i in candidates if i["item_id"] not in dropped]
    split.update({iid: "new" for iid in new_ids})
    hetero, nodes = graph.build_graph(
        inputs["items"], inputs["entities"], inputs["feeds"], gcfg.get("min_entity_items", 1), split=split,
        max_entity_share=gcfg.get("max_entity_share"), topic_rows=inputs["topics"], topic_list=inputs["topic_list"],
        embeddings=(inputs["emb"], inputs["index"]), similar=gcfg.get("similar"))
    return hetero, nodes, new_ids, dropped


def make_data(hetero, nodes: dict, labels: list[dict], reader_weight: float | None = None) -> ModelData:
    """ModelData for one version: train and validation masks and labels from its label snapshot;
    every other item (the new ones, unlabelled old ones) is scored only. Reader ratings weigh
    `reader_weight` in training, persona labels 1; None = no weights (v1, as in results_v1)."""
    ids = [i["id"] for i in nodes["item"]]
    pos = {iid: k for k, iid in enumerate(ids)}
    n = len(ids)
    masks = {s: np.zeros(n, dtype=bool) for s in SPLITS}
    y = np.zeros(n, dtype=int)
    weight = np.ones(n, dtype=float)
    for r in labels:
        k = pos.get(r["item_id"])
        if k is None:
            continue
        masks[r["part"]][k] = True
        y[k] = int(r["label"] == POSITIVE)
        if reader_weight is not None and r["origin"] == "reader":
            weight[k] = float(reader_weight)
    masks["test"] = ~(masks["train"] | masks["validation"])
    und, features, sim_ei, sim_w = flat_features(hetero)
    return ModelData(item_ids=ids, source_ids=[i["source_id"] for i in nodes["item"]], masks=masks, y=y,
                     persona_label=[""] * n, persona_prob=np.zeros(n), reader_y=np.full(n, -1),
                     features=features, hetero=und, similar_edge_index=sim_ei, similar_weight=sim_w,
                     info={"nodes": nodes}, weight=weight if reader_weight is not None else None)


# ---------------------------------------------------------------- labels


def reader_ratings(cfg: dict, cutoff: datetime | None = None, ratings_path: Path = PATHS["ratings"]) -> dict[str, dict]:
    """item_id -> the reader's latest rating up to `cutoff`: the rating form's test ratings and the
    feed's feedback, in time order (the later row wins)."""
    rows = [(ts(r["rated_at"]), 0, k, r) for k, r in enumerate(read_jsonl(ratings_path))]
    rows += [(ts(r["rated_at"]), 1, k, r) for k, r in enumerate(read_jsonl(Path(cfg["feedback_file"])))]
    out: dict[str, dict] = {}
    for when, *_, r in sorted(rows, key=lambda t: t[:3]):
        if cutoff is None or when <= cutoff:
            out[r["item_id"]] = r
    return out


def v1_labels(cfg: dict) -> list[dict]:
    """results_v1's training data: persona labels on the split's train and validation items (minus the
    exclusion list)."""
    mcfg, gcfg = _yaml(cfg["models_config"]), _yaml(cfg["graph_config"])
    excluded = load_exclusions(Path(gcfg["exclude_file"]) if gcfg.get("exclude_file") else None)
    persona = {r["item_id"]: r["label"] for r in graph.load_jsonl(Path(mcfg["labels"])) if r.get("label")}
    return [{"item_id": r["item_id"], "label": persona[r["item_id"]], "part": r["split"], "origin": "persona"}
            for r in graph.load_jsonl(Path(gcfg["split_file"]))
            if r["split"] in ("train", "validation") and r["item_id"] not in excluded]


def next_labels(cfg: dict, nodes: dict, cutoff: datetime, ratings_path: Path = PATHS["ratings"]) -> list[dict]:
    """Label snapshot for the next version (see the module docstring)."""
    mcfg = _yaml(cfg["models_config"])
    persona = {r["item_id"]: r["label"] for r in graph.load_jsonl(Path(mcfg["labels"])) if r.get("label")}
    items = {i["id"]: i for i in nodes["item"]}
    reader = {iid: r["rating"] for iid, r in reader_ratings(cfg, cutoff, ratings_path).items() if iid in items}
    by_src: dict[str, list[str]] = defaultdict(list)
    for iid in reader:
        by_src[items[iid]["source_id"]].append(iid)
    validation: set[str] = set()
    for ids in by_src.values():
        ids.sort(key=lambda i: (items[i]["published_at"] or "", i))
        k = int(len(ids) * cfg["validation_fraction"] + 0.5)
        validation.update(ids[len(ids) - k:] if k else [])
    rows = [{"item_id": iid, "label": lab, "part": "validation" if iid in validation else "train", "origin": "reader"}
            for iid, lab in sorted(reader.items())]
    rows += [{"item_id": iid, "label": persona[iid], "part": "train", "origin": "persona"}
             for iid, it in sorted(items.items()) if it.get("split") in SPLITS and iid not in reader and iid in persona]
    return rows


# ---------------------------------------------------------------- versions


def version_dirs(cfg: dict) -> list[Path]:
    root = Path(cfg["versions_dir"])
    dirs = [d for d in root.glob("v*") if (d / "version.json").exists() and re.fullmatch(r"v\d+", d.name)]
    return sorted(dirs, key=lambda d: int(d.name[1:]))


def load_version(d: Path) -> dict:
    return {**json.loads((d / "version.json").read_text(encoding="utf-8")), "labels": read_jsonl(d / "labels.jsonl")}


def model_entry(mcfg: dict, name: str) -> dict:
    entries = {m["name"]: m for m in mcfg["models"]}
    if name not in entries:
        raise ValueError(f"model {name!r} is not in the models config")
    return entries[name]


def base_params(mcfg: dict, entry: dict) -> dict:
    neural = mcfg.get("neural", {}) if entry["kind"] in ("mlp", "gcn", "transformer") else {}
    return {**neural, **entry.get("params", {})}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_version(d: Path, record: dict, labels: list[dict], extra_files: dict[str, str] | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "labels.jsonl", labels)
    for name, text in (extra_files or {}).items():
        (d / name).write_text(text, encoding="utf-8")
    (d / "version.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")  # last: marks it complete


def label_counts(labels: list[dict]) -> dict:
    c = Counter((r["origin"], r["part"]) for r in labels)
    pos = Counter((r["origin"], r["part"]) for r in labels if r["label"] == POSITIVE)
    return {f"{o}_{p}": {"items": c[(o, p)], POSITIVE: pos[(o, p)]} for o, p in sorted(c)}


FLAT = ("logreg", "random_forest", "gradient_boosting")
NEURAL = ("mlp", "gcn", "transformer")
SAVABLE = FLAT + NEURAL + ("source_only",)  # label propagation has no fitted parameters


def model_path(d: Path, kind: str, seed: int) -> Path:
    return d / "models" / f"seed_{seed}.{'pt' if kind in NEURAL else 'joblib'}"


def fit_one(version: dict, data: ModelData, seed: int) -> tuple[np.ndarray, object]:
    """Fit the recipe once: (scores for every item, the fitted model to save)."""
    from pnews.models import baselines, gnn

    kind, params = version["kind"], version["params"]
    if kind in baselines.BASELINES:
        return baselines.BASELINES[kind](data, params, seed, return_model=True)
    scores, _, model, g = gnn.fit_predict(kind, data, params, seed, return_model=True)
    return scores, {"state_dict": model.state_dict(), "edge_type_names": g["edge_type_names"]}


def save_model(path: Path, kind: str, obj) -> None:
    import joblib
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    if kind in NEURAL:
        torch.save(obj, path)
    else:
        joblib.dump(obj, path)


def load_model(path: Path, kind: str):
    import joblib
    import torch

    return torch.load(path, weights_only=True) if kind in NEURAL else joblib.load(path)  # our own local files


def predict_saved(version: dict, obj, data: ModelData) -> np.ndarray:
    """Scores for every item in `data` from a saved model; nothing is trained."""
    kind, params = version["kind"], version["params"]
    if kind == "source_only":
        return np.array([obj["rate"].get(s, obj["prior"]) for s in data.source_ids], dtype=float)
    if kind in FLAT:
        return obj.predict_proba(data.features[params["features"]])[:, 1].astype(float)
    if kind in NEURAL:
        import torch

        from pnews.models import gnn
        from pnews.models.data import to_torch_graph

        g = to_torch_graph(data.hetero, params.get("drop_relations"))
        if g["edge_type_names"] != obj["edge_type_names"]:
            raise ValueError(f"{version['version']}: the graph's edge types {g['edge_type_names']} differ from the "
                             f"saved model's {obj['edge_type_names']}")
        net = gnn.build_model(kind, g, params)
        net.load_state_dict(obj["state_dict"])
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(g)).numpy().astype(float)
    raise ValueError(f"no saved model for kind {kind!r}")


def v1_check(cfg: dict, version: dict, data: ModelData, log=print):
    """A check for v1's fit: scores on results_v1's validation and test items must equal its saved
    predictions (per seed). None when it cannot apply: no saved predictions, or a graph model on a
    graph that has grown since results_v1."""
    path = Path(cfg["v1_predictions"])
    if not path.exists():
        log(f"v1: {path} not found; fit not checked against results_v1")
        return None
    if version["kind"] not in FLAT + ("source_only",) and any(i.get("split") == "new" for i in data.info["nodes"]["item"]):
        log("v1: graph model on a grown graph; fit not checked against results_v1")
        return None
    saved: dict[int, dict[str, float]] = defaultdict(dict)
    for r in read_jsonl(path):
        if r["model"] == version["model"]:
            saved[r["seed"]][r["item_id"]] = r["score"]
    pos = {iid: k for k, iid in enumerate(data.item_ids)}

    def check(seed: int, scores: np.ndarray) -> None:
        worst = max((abs(float(scores[pos[i]]) - s) for i, s in saved[seed].items()), default=0.0)
        if not saved[seed] or worst > 1e-6:
            raise SystemExit(f"v1 seed {seed}: the fit differs from results_v1's saved predictions (largest difference "
                             f"{worst:.2e} over {len(saved[seed])} items); not saved")
        log(f"v1 seed {seed}: matches results_v1's saved predictions ({len(saved[seed])} items, largest difference {worst:.1e})")
    return check


def fit_and_save(version: dict, d: Path, data: ModelData, check=None) -> np.ndarray:
    """Creating a version: fit its recipe once per seed and save each fitted model (after `check`,
    if given). Mean score over seeds for every item."""
    if version["kind"] not in SAVABLE:
        raise ValueError(f"{version['kind']} cannot be a feed version: no fitted model to save")
    runs = []
    for seed in version["seeds"]:
        scores, obj = fit_one(version, data, seed)
        if check:
            check(seed, scores)
        save_model(model_path(d, version["kind"], seed), version["kind"], obj)
        runs.append(scores)
    return np.mean(runs, axis=0)


def version_scores(version: dict, d: Path, data: ModelData) -> np.ndarray:
    """Mean score over the version's seeds for every item in `data`, from its saved models only."""
    missing = [s for s in version["seeds"] if not model_path(d, version["kind"], s).exists()]
    if missing:
        raise SystemExit(f"{version['version']}: no saved model for seeds {missing} in {d / 'models'}; restore the "
                         "folder (models are git-ignored; push the ones you want to keep)")
    return np.mean([predict_saved(version, load_model(model_path(d, version["kind"], s), version["kind"]), data)
                    for s in version["seeds"]], axis=0)


def create_v1(cfg: dict, hetero, nodes: dict, now: datetime | None = None, log=print) -> Path:
    """v1: results_v1's selected grid point of the author's model on the persona labels, fitted per seed,
    checked against results_v1's saved predictions, saved. Once; afterwards it is only loaded."""
    d = Path(cfg["versions_dir"]) / "v1"
    if (d / "version.json").exists():
        return d
    mcfg = _yaml(cfg["models_config"])
    entry = model_entry(mcfg, cfg["v1_model"])
    res = json.loads(Path(cfg["results_v1"]).read_text(encoding="utf-8"))["models"][cfg["v1_model"]]
    labels = v1_labels(cfg)
    record = {"version": "v1", "created_at": now_iso(now), "cutoff": freeze_at(cfg).isoformat(), "model": entry["name"],
              "kind": entry["kind"], "params": {**base_params(mcfg, entry), **res["selected"]}, "seeds": mcfg["seeds"],
              "reader_weight": None, "label_counts": label_counts(labels), "git_commit": _git_commit(),
              "selection": f"author, Dec 5: results_v1's best model on the reader's ratings (test PR-AUC "
                           f"{res['test']['reader']['pr_auc'][0]:.3f}); trained on persona labels as in results_v1"}
    data = make_data(hetero, nodes, labels, None)
    log(f"creating v1 ({entry['name']}, {len(record['seeds'])} seeds)")
    fit_and_save(record, d, data, v1_check(cfg, record, data, log))
    write_version(d, record, labels)  # version.json last: v1 exists only with its models
    return d


def train_next(cfg: dict, now: datetime | None = None, inputs: dict | None = None,
               ratings_path: Path = PATHS["ratings"], log=print) -> Path:
    """Train the next version (see the module docstring); returns its folder."""
    from pnews import train
    from pnews.evaluate import mean_std

    now = now or datetime.now(timezone.utc)
    inputs = inputs or load_inputs(cfg)
    hetero, nodes, new_ids, _ = build_feed_graph(cfg, inputs)
    create_v1(cfg, hetero, nodes, log=log)
    dirs = version_dirs(cfg)
    name = f"v{int(dirs[-1].name[1:]) + 1}"
    labels = next_labels(cfg, nodes, now, ratings_path)
    counts = label_counts(labels)
    val_pos = counts.get("reader_validation", {}).get(POSITIVE, 0)
    if val_pos == 0:
        raise SystemExit("no more_like_this among the reader's validation ratings: rate more items first")
    mcfg = _yaml(cfg["models_config"])
    log(f"{name}: cutoff {now_iso(now)}; graph {len(nodes['item'])} items ({len(new_ids)} new); labels {counts}")
    candidates = []
    for rw in cfg["reader_weight"]:
        data = make_data(hetero, nodes, labels, reader_weight=rw)
        for entry in (m for m in mcfg["models"] if m["kind"] in SAVABLE):
            log(f"reader_weight {rw}: {entry['name']}")
            r = train.run_model(entry, data, mcfg)
            p = r["points"][r["best"]]
            candidates.append({"model": entry["name"], "kind": entry["kind"], "reader_weight": rw,
                               "grid_params": p["grid_params"], "params": p["params"],
                               "pr_auc": mean_std([x["validation"]["pr_auc"] for x in p["runs"]]),
                               "f1": mean_std([x["validation"]["f1"] for x in p["runs"]]),
                               "seconds": float(np.mean([x["seconds"] for x in p["runs"]]))})
    best = max(range(len(candidates)), key=lambda k: (candidates[k]["pr_auc"][0], -k))  # ties: first
    b = candidates[best]
    record = {"version": name, "created_at": now_iso(), "cutoff": now_iso(now), "model": b["model"], "kind": b["kind"],
              "params": b["params"], "seeds": mcfg["seeds"], "reader_weight": b["reader_weight"],
              "label_counts": counts, "git_commit": _git_commit(),
              "selection": f"best mean validation PR-AUC on the reader's ratings ({b['pr_auc'][0]:.3f} ± {b['pr_auc'][1]:.3f}) "
                           f"of {len(candidates)} candidates (models × reader weights, each at its best grid point)"}
    lines = [f"# {name}: candidates", "", f"Cutoff {record['cutoff']}. Validation: the reader's {counts['reader_validation']['items']} "
             f"most recent ratings per source ({val_pos} more_like_this). Selected: **{b['model']}**, reader weight {b['reader_weight']}.",
             "", "| model | reader weight | selected grid point | validation PR-AUC | validation F1 | seconds per run |",
             "|---|---:|---|---:|---:|---:|"]
    for c in candidates:
        gp = ", ".join(f"{k}={v}" for k, v in c["grid_params"].items()) or "—"
        lines.append(f"| {c['model']} | {c['reader_weight']} | {gp} | {c['pr_auc'][0]:.3f} ± {c['pr_auc'][1]:.3f} | "
                     f"{c['f1'][0]:.3f} ± {c['f1'][1]:.3f} | {c['seconds']:.1f} |")
    d = Path(cfg["versions_dir"]) / name
    log(f"{name}: fitting the selected recipe per seed and saving the models")
    fit_and_save(record, d, make_data(hetero, nodes, labels, b["reader_weight"]))
    write_version(d, record, labels, {"candidates.md": "\n".join(lines) + "\n",
                                      "candidates.json": json.dumps(candidates, indent=2) + "\n"})  # version.json last
    log(f"{name}: {b['model']} (reader weight {b['reader_weight']}), validation PR-AUC {b['pr_auc'][0]:.3f}")
    return d


# ---------------------------------------------------------------- the feed


def ranking(scores: dict[str, float], pool: list[str]) -> list[str]:
    return sorted(pool, key=lambda i: (-scores[i], i))


def team_draft(rank_a: list[str], rank_b: list[str] | None, rng: random.Random) -> list[tuple[str, str]]:
    """Team-draft interleaving: in each round a coin decides which ranking picks first; each picks
    its best item not yet taken. Returns (item, "A" or "B"). With one ranking, all are A's."""
    if rank_b is None:
        return [(i, "A") for i in rank_a]
    taken, out = set(), []
    ia = ib = 0
    total = len(set(rank_a) | set(rank_b))
    while len(out) < total:
        order = ("A", "B") if rng.random() < 0.5 else ("B", "A")
        for team in order:
            ranks, k = (rank_a, ia) if team == "A" else (rank_b, ib)
            while k < len(ranks) and ranks[k] in taken:
                k += 1
            if k < len(ranks):
                taken.add(ranks[k])
                out.append((ranks[k], team))
                k += 1
            if team == "A":
                ia = k
            else:
                ib = k
    return out


def arrange(pool: list[str], scores: dict[str, dict[str, float]], live: list[str], seed: int, every: int,
            offset: int) -> list[dict]:
    """Feed order: team draft of the live versions (live[0] = newest = A), and at every `every`-th
    position (from `offset`, 0-based) a random item from those not placed yet."""
    rng = random.Random(seed)
    rank_a = ranking(scores[live[0]], pool)
    rank_b = ranking(scores[live[1]], pool) if len(live) > 1 else None
    drafted = team_draft(rank_a, rank_b, rng)
    placed, out, k = set(), [], 0
    while len(out) < len(pool):
        pos = len(out)
        if pos % every == offset:
            rest = sorted(set(pool) - placed)
            iid, slot = rest[rng.randrange(len(rest))], "random"
        else:
            while drafted[k][0] in placed:
                k += 1
            iid, team = drafted[k]
            slot = live[0] if team == "A" else live[1]
        placed.add(iid)
        out.append({"item_id": iid, "slot": slot, "position": pos + 1})
    return out


def context_line(iid: str, liked: list[str], ctx: dict, cfg: dict) -> str:
    """Template line from the item's own data and the reader's liked items: no model output, no LLM."""
    parts = []
    topics = ctx["topics"].get(iid) or []
    if topics:
        parts.append("Topics: " + ", ".join(t.replace("_", " ") for t in topics))
    x, index = ctx["x"], ctx["index"]
    others = [i for i in liked if i in index and i != iid]
    if others and iid in index:
        sims = x[[index[i] for i in others]] @ x[index[iid]]
        k = int(np.argmax(sims))
        if sims[k] >= cfg["context"]["min_cosine"]:
            parts.append(f"Similar to an item you liked: “{ctx['titles'].get(others[k], '')}”")
    counts = ctx["liked_entity_counts"]
    shared = sorted(((counts[e], n) for e, n in ctx["entities"].get(iid, []) if counts.get(e, 0) >= cfg["context"]["min_liked_items"]),
                    reverse=True)
    if shared:
        parts.append(f"Mentions {shared[0][1]} (in {shared[0][0]} items you liked)")
    return " · ".join(parts)


def rebuild(cfg: dict, now: datetime | None = None, inputs: dict | None = None, ratings_path: Path = PATHS["ratings"],
            paths: dict = PATHS, log=print) -> dict:
    """Score the new items with the live versions and write a new feed snapshot."""
    inputs = inputs or load_inputs(cfg, paths)
    hetero, nodes, new_ids, dropped = build_feed_graph(cfg, inputs)
    create_v1(cfg, hetero, nodes, log=log)
    dirs = version_dirs(cfg)[-2:][::-1]  # newest first
    versions = [load_version(d) for d in dirs]
    live = [v["version"] for v in versions]
    pos = {i["id"]: k for k, i in enumerate(nodes["item"])}
    scores: dict[str, dict[str, float]] = {}
    for d, v in zip(dirs, versions):
        data = make_data(hetero, nodes, v["labels"], v["reader_weight"])
        log(f"scoring {len(new_ids)} new items with {v['version']} ({v['model']}, {len(v['seeds'])} seeds)")
        s = version_scores(v, d, data)
        scores[v["version"]] = {iid: round(float(s[pos[iid]]), 6) for iid in new_ids}
    rated = reader_ratings(cfg, None, ratings_path)
    pool = sorted(iid for iid in new_ids if iid not in rated)
    built_at = now_iso(now)
    seed = int(hashlib.sha256(f"{cfg['seed']}:{built_at}".encode()).hexdigest()[:8], 16)
    order = arrange(pool, scores, live, seed, cfg["discovery_every"], cfg["discovery_offset"]) if pool else []

    # What the page shows for every new item (feed and history): metadata, text, context line.
    feeds = {f["id"]: f["name"] for f in inputs["feeds"]}
    items = {i["item_id"]: i for i in inputs["items"]}
    content = load_content(paths["content"])
    max_words = _yaml(paths["input_config"])["max_input_words"]
    x = inputs["emb"] / np.linalg.norm(inputs["emb"], axis=1, keepdims=True).clip(min=1e-12)
    ent = {r["item_id"]: [(e["entity_id"], e["name"]) for e in r.get("entities", [])] for r in inputs["entities"]}
    liked = sorted(iid for iid, r in rated.items() if r["rating"] == POSITIVE)
    liked_entities = Counter(e for iid in liked for e in {e for e, _ in ent.get(iid, [])})
    ctx = {"topics": {r["item_id"]: r["topics"] for r in inputs["topics"]}, "x": x, "index": inputs["index"],
           "titles": {iid: items[iid]["title"] for iid in liked if iid in items}, "entities": ent,
           "liked_entity_counts": liked_entities}
    meta = {}
    for iid in new_ids:
        it = items[iid]
        inp = build_input(it, content.get(iid), max_words)
        meta[iid] = {"source": feeds[it["source_id"]], "title": inp["title"], "url": it.get("url"),
                     "published": (it.get("published_at") or "")[:10], "summary": it.get("summary") or "",
                     "text": inp["text"], "text_source": inp["text_source"],
                     "context": context_line(iid, liked, ctx, cfg)}
    log(f"graph tab: laying out {len(nodes['item'])} items with their sources, topics and entities")
    save_graph_view(cfg, hetero, nodes, new_ids, inputs, built_at)
    snapshot = {"built_at": built_at, "window": live[0], "live": live, "seed": seed, "order": order,
                "scores": scores, "meta": meta, "excluded": dropped,
                "counts": {"new_items": len(new_ids), "unrated": len(pool), "excluded": len(dropped)}}
    out = Path(cfg["feed_dir"]) / "snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    log(f"feed: {len(pool)} unrated of {len(new_ids)} new items ({len(dropped)} excluded); live {', '.join(live)}")
    return snapshot


def save_graph_view(cfg: dict, hetero, nodes: dict, new_ids: list[str], inputs: dict, built_at: str) -> dict:
    """The Graph tab's saved graph and layout for this feed snapshot (see pnews.feed_graph)."""
    from pnews import feed_graph

    view = feed_graph.build_view(hetero, nodes, new_ids, {f["id"]: f["name"] for f in inputs["feeds"]}, built_at,
                                 cfg["seed"], cfg["graph"]["layout_iterations"])
    feed_graph.write_view(cfg, view)
    return view


def graph_view(cfg: dict, snapshot: dict) -> dict:
    """The saved graph for this snapshot; laid out now if missing or older than the snapshot."""
    from pnews import feed_graph

    view = feed_graph.load_view(cfg)
    if view and view["built_at"] == snapshot["built_at"]:
        return view
    inputs = load_inputs(cfg)
    hetero, nodes, new_ids, _ = build_feed_graph(cfg, inputs)
    return save_graph_view(cfg, hetero, nodes, new_ids, inputs, snapshot["built_at"])


def load_snapshot(cfg: dict) -> dict | None:
    p = Path(cfg["feed_dir"]) / "snapshot.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------- feedback


def feedback_rows(cfg: dict) -> list[dict]:
    return read_jsonl(Path(cfg["feedback_file"]))


def record_rating(cfg: dict, snapshot: dict, item_id: str, label: str, now: datetime | None = None) -> dict:
    """Save a rating, credited to the version (or random slot) that showed the item. One row per
    item: a re-rating replaces the row (the last label counts, earlier ones are not kept) and keeps
    the first rating's window, slot and time (`first_rated_at`); a first rating takes the slot that
    first showed the item in the current window (shown log), else its place in the snapshot."""
    if label not in cfg["labels"]:
        raise ValueError(f"unknown label {label!r}")
    rows = feedback_rows(cfg)
    first = next((r for r in rows if r["item_id"] == item_id), None)
    if first:
        place = {k: first[k] for k in ("window", "slot", "position", "scores")}
    else:
        row = next((r for r in read_jsonl(Path(cfg["shown_file"]))
                    if r["item_id"] == item_id and r["window"] == snapshot["window"]), None)
        row = row or next((r for r in snapshot["order"] if r["item_id"] == item_id), None)
        if row is None:
            raise ValueError(f"{item_id} is not in the feed")
        place = {"window": snapshot["window"], "slot": row["slot"], "position": row["position"],
                 "scores": {v: s[item_id] for v, s in snapshot["scores"].items() if item_id in s}}
    when = now_iso(now)
    out = {"item_id": item_id, "rating": label, "rated_at": when,
           "first_rated_at": first.get("first_rated_at", first["rated_at"]) if first else when,
           **place, "rater": cfg["rater"], "app": "feed_v1", "rerating": first is not None}
    write_jsonl(Path(cfg["feedback_file"]), [r for r in rows if r["item_id"] != item_id] + [out])
    return out


def log_shown(cfg: dict, snapshot: dict, item_ids: list[str], now: datetime | None = None) -> int:
    """Record that these feed items were shown, once per item and window, with each live version's
    score. Returns rows added."""
    path = Path(cfg["shown_file"])
    seen = {(r["window"], r["item_id"]) for r in read_jsonl(path)}
    place = {r["item_id"]: r for r in snapshot["order"]}
    added = 0
    for iid in item_ids:
        if (snapshot["window"], iid) not in seen and iid in place:
            append_jsonl(path, {"item_id": iid, "window": snapshot["window"], "slot": place[iid]["slot"],
                                "position": place[iid]["position"], "shown_at": now_iso(now),
                                "scores": {v: sc[iid] for v, sc in snapshot["scores"].items() if iid in sc}})
            added += 1
    return added


def window_results(cfg: dict) -> list[dict]:
    """Per window and slot: items shown, rated, liked (latest rating per item; credited to the slot
    the item was shown in)."""
    shown = Counter((r["window"], r["slot"]) for r in read_jsonl(Path(cfg["shown_file"])))
    latest: dict[str, dict] = {}
    for r in feedback_rows(cfg):
        latest[r["item_id"]] = r
    rated, liked, less = Counter(), Counter(), Counter()
    for r in latest.values():
        k = (r["window"], r["slot"])
        rated[k] += 1
        liked[k] += r["rating"] == POSITIVE
        less[k] += r["rating"] == "show_less"
    keys = sorted(set(shown) | set(rated), key=lambda k: (int(k[0][1:]), k[1] == "random", k[1]))
    return [{"window": w, "slot": s, "shown": shown[(w, s)], "rated": rated[(w, s)], "liked": liked[(w, s)],
             "show_less": less[(w, s)]} for w, s in keys]


def sign_test(a: int, b: int) -> float:
    """Two-sided exact sign test: the chance of a split at least as uneven as a : b if each of the
    a + b cases were equally likely to fall on either side."""
    n = a + b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(max(a, b), n + 1)) / 2 ** n)


def interleaving(results: list[dict]) -> list[dict]:
    """Per window with two live versions (the newest and the previous one, interleaved by team draft):
    items shown and liked from each version's picks, the winner (more liked items) and a sign test on
    which version the liked items came from (the plan's "interleaving wins", decided with the author
    Dec 12: one comparison per window). The random slot is left out."""
    out = []
    for w in dict.fromkeys(r["window"] for r in results):
        rows = {r["slot"]: r for r in results if r["window"] == w and r["slot"] != "random"}
        other = [s for s in rows if s != w]
        if w not in rows or len(other) != 1:
            continue  # a window with one live version (v1) has nothing to compare
        new, old = rows[w], rows[other[0]]
        winner = w if new["liked"] > old["liked"] else other[0] if old["liked"] > new["liked"] else "tie"
        out.append({"window": w, "newest": w, "previous": other[0], "shown": (new["shown"], old["shown"]),
                    "liked": (new["liked"], old["liked"]), "winner": winner,
                    "sign_test_p": sign_test(new["liked"], old["liked"])})
    return out


def report(cfg: dict) -> str:
    vs = [load_version(d) for d in version_dirs(cfg)]
    lines = ["# Feed versions (experimental extension)", "",
             "Never part of results_v1. Each version is one fixed model (saved per seed when the version is created) that "
             "scores new items without training. Results per window: the ratings made while that version was the newest, credited to the "
             "version (or the random discovery slot) that showed the item.", "",
             "| version | cutoff | model | reader weight | labels (reader train / validation / persona) | selection |",
             "|---|---|---|---:|---|---|"]
    for v in vs:
        c = v["label_counts"]
        n = lambda k: f"{c[k]['items']} ({c[k][POSITIVE]})" if k in c else "0"
        lines.append(f"| {v['version']} | {v['cutoff'][:16]} | {v['model']} | {v['reader_weight'] or '—'} | "
                     f"{n('reader_train')} / {n('reader_validation')} / {n('persona_train')} + {n('persona_validation')} | "
                     f"{v['selection']} |")
    lines += ["", "Counts in brackets: more_like_this.", "", "| window | shown by | shown | rated | liked | liked / shown | liked / rated | show less |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    pct = lambda a, b: f"{a / b:.0%}" if b else "—"
    results = window_results(cfg)
    for r in results:
        lines.append(f"| {r['window']} | {r['slot']} | {r['shown']} | {r['rated']} | {r['liked']} | "
                     f"{pct(r['liked'], r['shown'])} | {pct(r['liked'], r['rated'])} | {r['show_less']} |")
    duels = interleaving(results)
    if duels:
        lines += ["", "Interleaving: in a window with two live versions, the newest wins if more of the liked items are its picks "
                  "(team draft gives both versions the same number of places at every depth of the feed). Sign test: two-sided, "
                  "the chance of a split at least this uneven if a liked item were equally likely to be either version's pick. "
                  "All ratings come from one reader, so p is indicative.", "",
                  "| window | newest vs. previous | shown | liked | winner | sign test p |", "|---|---|---:|---:|---|---:|"]
        for d in duels:
            lines.append(f"| {d['window']} | {d['newest']} vs. {d['previous']} | {d['shown'][0]} / {d['shown'][1]} | "
                         f"{d['liked'][0]} / {d['liked'][1]} | {d['winner']} | {d['sign_test_p']:.3f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- background jobs


def job_path(cfg: dict) -> Path:
    return Path(cfg["feed_dir"]) / "job.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def job_status(cfg: dict) -> dict | None:
    p = job_path(cfg)
    if not p.exists():
        return None
    job = json.loads(p.read_text(encoding="utf-8"))
    if "finished_at" not in job and not _alive(job["pid"]):
        job["state"] = "stopped"  # killed or crashed before writing its end
    else:
        job["state"] = "finished" if "finished_at" in job else "running"
    return job


def start_job(cfg: dict, kind: str) -> dict:
    """Run `python -m pnews.feed <kind>` in the background (one job at a time); output to a log file."""
    if kind not in ("fetch", "train"):
        raise ValueError(kind)
    job = job_status(cfg)
    if job and job["state"] == "running":
        raise RuntimeError(f"a {job['kind']} job is still running")
    log = Path(cfg["feed_dir"]) / f"{kind}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-u", "-m", "pnews.feed", kind], stdout=fh, stderr=subprocess.STDOUT,
                             cwd=REPO, start_new_session=True)
    job = {"kind": kind, "pid": p.pid, "started_at": now_iso(), "log": str(log)}
    job_path(cfg).write_text(json.dumps(job), encoding="utf-8")
    return job


def _finish_job(cfg: dict, code: int) -> None:
    p = job_path(cfg)
    if p.exists():
        job = json.loads(p.read_text(encoding="utf-8"))
        if job.get("pid") == os.getpid():
            job.update(finished_at=now_iso(), exit_code=code)
            p.write_text(json.dumps(job), encoding="utf-8")


def fetch(cfg: dict) -> int:
    """Collect and process new items (never the persona labeller), then rebuild the feed."""
    from pnews import collect, content, embed, enrich, topics

    steps = [("collect", collect.main, ["--since", str(cfg["since"])]), ("article text", content.main, []),
             ("entities (LLM)", enrich.main, []), ("topics (decision model)", topics.main, []),
             ("embeddings", embed.main, [])]
    for name, fn, argv in steps:
        print(f"\n== {name}", flush=True)
        code = fn(argv)
        if code:
            print(f"== {name} failed (exit {code})", flush=True)
            return code
    print("\n== scoring and feed", flush=True)
    rebuild(cfg)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fetch", "train", "report"])
    ap.add_argument("--config", type=Path, default=Path("config/feed.yml"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)  # as pnews.train
    code = 1
    try:
        if args.command == "fetch":
            code = fetch(cfg)
        elif args.command == "train":
            t0 = time.time()
            train_next(cfg)
            print(f"\ntraining took {(time.time() - t0) / 60:.1f} min", flush=True)
            print("\n== scoring and feed", flush=True)
            rebuild(cfg)
            code = 0
        else:
            text = report(cfg)
            args.tables.mkdir(parents=True, exist_ok=True)
            (args.tables / "feed_versions.md").write_text(text, encoding="utf-8")
            print(text)
            code = 0
    except SystemExit as exc:
        print(exc, flush=True)
        code = exc.code if isinstance(exc.code, int) else 1
    finally:
        _finish_job(cfg, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
