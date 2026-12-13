"""Build the heterogeneous item graph and report its statistics.

Nodes: items, sources, entities and (v1) topics. Edges:
    (item, from, source)       every item -> the feed it came from
    (item, mentions, entity)   validated entities of the item (data/enrichment/entities.jsonl)
    (item, about, topic)       v1: the item's 1-3 topics (data/topics/topics.jsonl), weight = P(topic)
    (item, similar, item)      v1: k nearest items by embedding cosine, optionally above a minimum
plus the reverse of each (PyG ToUndirected: rev_from, rev_mentions, rev_about; `similar` made
symmetric) so messages flow both ways.

Which items: v0 takes every item with an enrichment row; v1 takes the items of the split
(`split_file`, all three parts in one graph: the transductive setting) minus the exclusion
list (`exclude_file`), and stores train/val/test masks on the item nodes. Labels and ratings
are never read here.

Node features: item = text embedding (v1; none in v0), source = one-hot id, entity = one-hot
type, topic = one-hot id. Entities need at least `min_entity_items` items; `max_entity_share`
drops hub entities mentioned by more than that share of items (null keeps all, as in v1).

Outputs:
    data/graphs/graph_<version>.pt           PyG HeteroData (git-ignored, rebuildable)
    data/graphs/graph_<version>_nodes.json   node index -> id, per node type
    report/tables/graph_<version>_stats.json / .md   counts, degrees, isolated items per edge type
    report/figures/graph_<version>_degree.png    degree distributions
    report/figures/graph_<version>_network.png   items, sources and shared entities (v0) or topics (v1)
    data/graphs/graph_<version>.gexf         for Gephi / Gephi Lite (all nodes, with attributes)

Usage:
    uv run python -m pnews.graph
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import yaml
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from pnews.collect import load_feeds
from pnews.content import load_items
from pnews.enrich import ENTITY_TYPES

FROM = ("item", "from", "source")
MENTIONS = ("item", "mentions", "entity")
ABOUT = ("item", "about", "topic")
SIMILAR = ("item", "similar", "item")


# ---------------------------------------------------------------- build


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def knn_pairs(x: np.ndarray, k: int, min_cosine: float | None = None) -> list[tuple[int, int, float]]:
    """Undirected item pairs (a < b, cosine): each item's k most similar others (union over both
    ends), keeping pairs with cosine >= min_cosine. Rows are normalized here; ties go to the
    lower index, so the result is deterministic."""
    if len(x) < 2 or k <= 0:
        return []
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    sim = (x @ x.T).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    pairs: dict[tuple[int, int], float] = {}
    for a in range(len(x)):
        for b in np.argsort(-sim[a], kind="stable")[: min(k, len(x) - 1)]:
            c = float(sim[a, b])
            if min_cosine is None or c >= min_cosine:
                pairs[(min(a, int(b)), max(a, int(b)))] = round(c, 6)
    return [(a, b, c) for (a, b), c in sorted(pairs.items())]


load_entity_rows = load_jsonl  # name used by the notebook


def build_graph(items: list[dict], entity_rows: list[dict], feeds: list[dict], min_entity_items: int = 1, *,
                split: dict[str, str] | None = None, max_entity_share: float | None = None,
                topic_rows: list[dict] | None = None, topic_list: list[dict] | None = None,
                embeddings: tuple[np.ndarray, dict[str, int]] | None = None,
                similar: dict | None = None) -> tuple[HeteroData, dict]:
    """Return (HeteroData with forward edges only, node tables). Deterministic for the same inputs.

    v0 uses the first four arguments only. v1 adds `split` (item_id -> train/validation/test:
    only these items, with masks), `topic_rows` + `topic_list` (about edges), `embeddings`
    ((matrix, item_id -> row): item features) and `similar` ({"k", "min_cosine"}: needs embeddings)."""
    feed_ids = [f["id"] for f in feeds]
    rows = {r["item_id"]: r for r in entity_rows}
    graph_items = [i for i in items if i["item_id"] in rows and i["source_id"] in feed_ids
                   and (split is None or i["item_id"] in split)]
    graph_items.sort(key=lambda i: (i["published_at"] or "", i["item_id"]))  # time order
    if split is not None and len(graph_items) != len(split):
        missing = len(set(split) - {i["item_id"] for i in graph_items})
        raise ValueError(f"{missing} split items have no item row, enrichment row or configured source")

    # Entities: keep those mentioned by >= min_entity_items graph items (and, if set, by at most
    # max_entity_share of them).
    ent_info: dict[str, dict] = {}
    ent_items: dict[str, set] = defaultdict(set)
    for item in graph_items:
        for e in rows[item["item_id"]]["entities"]:
            ent_info.setdefault(e["entity_id"], {"id": e["entity_id"], "name": e["name"], "type": e["type"]})
            ent_items[e["entity_id"]].add(item["item_id"])
    max_items = len(graph_items) * max_entity_share if max_entity_share is not None else float("inf")
    kept_entities = sorted(eid for eid, its in ent_items.items() if min_entity_items <= len(its) <= max_items)
    hubs = sorted((eid for eid, its in ent_items.items() if len(its) > max_items), key=lambda e: (-len(ent_items[e]), e))

    item_idx = {i["item_id"]: n for n, i in enumerate(graph_items)}
    source_idx = {sid: n for n, sid in enumerate(feed_ids)}
    entity_idx = {eid: n for n, eid in enumerate(kept_entities)}

    from_edges = [(item_idx[i["item_id"]], source_idx[i["source_id"]]) for i in graph_items]
    mention_edges = sorted({
        (item_idx[i["item_id"]], entity_idx[e["entity_id"]])
        for i in graph_items for e in rows[i["item_id"]]["entities"] if e["entity_id"] in entity_idx
    })

    data = HeteroData()
    data["item"].num_nodes = len(graph_items)
    data["item"].published_ts = torch.tensor(
        [datetime.fromisoformat(i["published_at"]).timestamp() if i["published_at"] else float("nan") for i in graph_items],
        dtype=torch.float64,
    )
    data["source"].x = torch.eye(len(feed_ids))
    data["entity"].x = torch.tensor(
        [[1.0 if ent_info[eid]["type"] == t else 0.0 for t in ENTITY_TYPES] for eid in kept_entities]
    ).reshape(len(kept_entities), len(ENTITY_TYPES))
    data[FROM].edge_index = _edge_index(from_edges)
    data[MENTIONS].edge_index = _edge_index(mention_edges)

    if split is not None:
        for part, name in (("train", "train_mask"), ("validation", "val_mask"), ("test", "test_mask")):
            data["item"][name] = torch.tensor([split[i["item_id"]] == part for i in graph_items])

    topic_ids: list[str] = []
    if topic_rows is not None:
        if topic_list is None:
            raise ValueError("topic_rows need topic_list")
        topic_ids = [t["id"] for t in topic_list]
        topic_idx = {t: n for n, t in enumerate(topic_ids)}
        trow = {r["item_id"]: r for r in topic_rows}
        about = []
        for i in graph_items:
            r = trow.get(i["item_id"])
            if r is None:
                raise ValueError(f"item {i['item_id']} has no topic row")
            for t in sorted(r["topics"], key=topic_idx.__getitem__):
                about.append((item_idx[i["item_id"]], topic_idx[t], float(r["probs"][t])))
        data["topic"].x = torch.eye(len(topic_ids))
        data[ABOUT].edge_index = _edge_index([(a, b) for a, b, _ in about])
        data[ABOUT].edge_weight = torch.tensor([w for *_, w in about], dtype=torch.float32)

    sim_info = None
    if embeddings is not None:
        matrix, index = embeddings
        missing = [i["item_id"] for i in graph_items if i["item_id"] not in index]
        if missing:
            raise ValueError(f"{len(missing)} graph items have no embedding (first: {missing[0]})")
        x = np.stack([matrix[index[i["item_id"]]] for i in graph_items]).astype(np.float32)
        data["item"].x = torch.from_numpy(x)
        if similar is not None:
            pairs = knn_pairs(x, similar["k"], similar.get("min_cosine"))
            data[SIMILAR].edge_index = _edge_index([(a, b) for a, b, _ in pairs])
            data[SIMILAR].edge_weight = torch.tensor([c for *_, c in pairs], dtype=torch.float32)
            sim_info = {"k": similar["k"], "min_cosine": similar.get("min_cosine"),
                        "kth_neighbour_cosine": _quantiles(_kth_cosines(x, similar["k"]))}
    elif similar is not None:
        raise ValueError("similar edges need embeddings")

    nodes = {
        "item": [{"id": i["item_id"], "source_id": i["source_id"], "title": i["title"], "url": i.get("url"),
                  "published_at": i["published_at"], **({"split": split[i["item_id"]]} if split else {})}
                 for i in graph_items],
        "source": [{"id": f["id"], "name": f["name"]} for f in feeds],
        "entity": [ent_info[eid] for eid in kept_entities],
        "topic": [{"id": t} for t in topic_ids],
        "entity_types": list(ENTITY_TYPES),
        "min_entity_items": min_entity_items,
        "max_entity_share": max_entity_share,
        "dropped_hub_entities": [{**ent_info[e], "items": len(ent_items[e])} for e in hubs],
        "similar": sim_info,
    }
    return data, nodes


def _kth_cosines(x: np.ndarray, k: int) -> list[float]:
    """Cosine of each item's k-th most similar other item (before any minimum)."""
    if len(x) <= k:
        return []
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return np.sort(sim, axis=1)[:, -k].tolist()


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    q = np.quantile(values, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    return {name: round(float(v), 3) for name, v in zip(("min", "p05", "p25", "median", "p75", "p95", "max"), q)}


def _edge_index(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


# ---------------------------------------------------------------- statistics


def _summary(values: list[int]) -> dict:
    if not values:
        return {"min": 0, "median": 0, "mean": 0, "max": 0}
    return {"min": min(values), "median": statistics.median(values), "mean": round(statistics.mean(values), 2), "max": max(values)}


def compute_stats(data: HeteroData, nodes: dict) -> dict:
    items, entities = nodes["item"], nodes["entity"]
    src, dst = data[MENTIONS].edge_index.tolist() if data[MENTIONS].edge_index.numel() else ([], [])

    ent_deg = Counter(dst)                    # items per entity
    item_deg = Counter(src)                   # entities per item
    item_degrees = [item_deg.get(n, 0) for n in range(len(items))]
    ent_degrees = [ent_deg.get(n, 0) for n in range(len(entities))]
    ent_sources = defaultdict(set)
    for i, e in zip(src, dst):
        ent_sources[e].add(items[i]["source_id"])

    # Items linked through a shared entity (the structure a graph model can use beyond the source).
    items_of_entity = defaultdict(list)
    for i, e in zip(src, dst):
        items_of_entity[e].append(i)
    proj = nx.Graph()
    proj.add_nodes_from(range(len(items)))
    for its in items_of_entity.values():
        proj.add_edges_from(combinations(sorted(its), 2))
    cross = sum(1 for a, b in proj.edges if items[a]["source_id"] != items[b]["source_id"])
    comps = sorted((len(c) for c in nx.connected_components(proj)), reverse=True)

    # Whole graph, undirected, all node types.
    full = nx.Graph()
    full.add_nodes_from(("item", n) for n in range(len(items)))
    full.add_nodes_from(("source", n) for n in range(len(nodes["source"])))
    full.add_nodes_from(("entity", n) for n in range(len(entities)))
    fs, fd = data[FROM].edge_index.tolist() if data[FROM].edge_index.numel() else ([], [])
    full.add_edges_from((("item", a), ("source", b)) for a, b in zip(fs, fd))
    full.add_edges_from((("item", a), ("entity", b)) for a, b in zip(src, dst))
    ts, td = _pairs(data, ABOUT)
    full.add_nodes_from(("topic", n) for n in range(len(nodes.get("topic", []))))
    full.add_edges_from((("item", a), ("topic", b)) for a, b in zip(ts, td))
    ss, sd = _pairs(data, SIMILAR)
    full.add_edges_from((("item", a), ("item", b)) for a, b in zip(ss, sd))

    per_source = Counter(i["source_id"] for i in items)
    n_items = len(items)
    # Sparsity: items with no other item one hop away (through a shared node, or a similar edge).
    linked = {
        "source": _linked_via(fs, fd, n_items),
        "entities": _linked_via(src, dst, n_items),
        "topics": _linked_via(ts, td, n_items) if ABOUT in data.edge_types else None,
        "similar": (set(ss) | set(sd)) if SIMILAR in data.edge_types else None,
    }
    content = set().union(*(v for k, v in linked.items() if k != "source" and v is not None))
    isolated = {k: n_items - len(v) for k, v in linked.items() if v is not None}
    isolated["entities, topics or similar"] = n_items - len(content)
    isolated["any edge type"] = n_items - len(content | linked["source"])
    out = {
        "nodes": {"item": len(items), "source": len(nodes["source"]), "entity": len(entities),
                  **({"topic": len(nodes["topic"])} if nodes.get("topic") else {}), "total": full.number_of_nodes()},
        "edges": {"from": len(fs), "mentions": len(src), **({"about": len(ts)} if ABOUT in data.edge_types else {}),
                  **({"similar": len(ss)} if SIMILAR in data.edge_types else {}),
                  "total_undirected": full.number_of_edges()},
        "split": dict(Counter(i["split"] for i in items)) if items and "split" in items[0] else None,
        "excluded_items": nodes.get("excluded_items", 0),
        "isolated_items": isolated,
        "max_entity_share": nodes.get("max_entity_share"),
        "dropped_hub_entities": nodes.get("dropped_hub_entities", []),
        "min_entity_items": nodes["min_entity_items"],
        "items_per_source": dict(sorted(per_source.items())),
        "entities_by_type": dict(Counter(e["type"] for e in entities)),
        "entity_degree": {
            **_summary(ent_degrees),
            "histogram": dict(sorted(Counter(ent_degrees).items())),
            "singletons": sum(1 for d in ent_degrees if d == 1),
            "multi_source": sum(1 for s in ent_sources.values() if len(s) > 1),
        },
        "item_degree": {**_summary(item_degrees), "items_without_entities": sum(1 for d in item_degrees if d == 0)},
        "item_links_via_entities": {
            "item_pairs": proj.number_of_edges(),
            "cross_source_pairs": cross,
            "items_with_a_link": sum(1 for n in proj.nodes if proj.degree(n) > 0),
            "components": len(comps),
            "largest_component": comps[0] if comps else 0,
        },
        "full_graph": {
            "connected_components": nx.number_connected_components(full),
            "density": round(nx.density(full), 5),
        },
        "top_entities": [
            {"name": entities[e]["name"], "type": entities[e]["type"], "items": d, "sources": len(ent_sources[e])}
            for e, d in sorted(ent_deg.items(), key=lambda kv: (-kv[1], entities[kv[0]]["id"]))[:15]
        ],
    }
    if ABOUT in data.edge_types:
        per_topic = Counter(td)
        out["topics"] = {"items_per_topic": {nodes["topic"][t]["id"]: per_topic.get(t, 0) for t in range(len(nodes["topic"]))},
                         "topics_per_item": dict(sorted(Counter(Counter(ts).get(n, 0) for n in range(n_items)).items()))}
    if SIMILAR in data.edge_types:
        sdeg = Counter(ss) + Counter(sd)
        w = data[SIMILAR].edge_weight.tolist()
        out["similar"] = {**(nodes.get("similar") or {}), "degree": _summary([sdeg.get(n, 0) for n in range(n_items)]),
                          "edge_cosine": _quantiles(w),
                          "cross_source_pairs": sum(items[a]["source_id"] != items[b]["source_id"] for a, b in zip(ss, sd))}
    return out


def _pairs(data: HeteroData, rel: tuple) -> tuple[list[int], list[int]]:
    if rel not in data.edge_types or not data[rel].edge_index.numel():
        return [], []
    a, b = data[rel].edge_index.tolist()
    return a, b


def _linked_via(items_side: list[int], other_side: list[int], n_items: int) -> set[int]:
    """Items that share at least one node of the other type with another item."""
    deg = Counter(other_side)
    return {i for i, o in zip(items_side, other_side) if deg[o] > 1}


def stats_markdown(stats: dict, version: str) -> str:
    n, e, ed, idg, lk = stats["nodes"], stats["edges"], stats["entity_degree"], stats["item_degree"], stats["item_links_via_entities"]
    lines = [
        f"# Graph {version}: statistics",
        "",
        f"Entities kept if mentioned by at least {stats['min_entity_items']} item(s)"
        + (f" and by at most {stats['max_entity_share']:.0%} of items ({len(stats['dropped_hub_entities'])} hub entities dropped)."
           if stats.get("max_entity_share") is not None else ".")
        + (f" Items: the split ({', '.join(f'{k} {v}' for k, v in stats['split'].items())}), all in one graph; no labels."
           if stats.get("split") else "")
        + (f" {stats['excluded_items']} items on the exclusion list left out." if stats.get("excluded_items") else ""),
        "",
        "| Nodes | Count |", "|---|---|",
        f"| item | {n['item']} |", f"| source | {n['source']} |", f"| entity | {n['entity']} |",
        *([f"| topic | {n['topic']} |"] if "topic" in n else []), f"| **total** | **{n['total']}** |",
        "",
        "| Edges (one direction) | Count |", "|---|---|",
        f"| item → source (`from`) | {e['from']} |", f"| item → entity (`mentions`) | {e['mentions']} |",
        *([f"| item → topic (`about`) | {e['about']} |"] if "about" in e else []),
        *([f"| item — item (`similar`, undirected) | {e['similar']} |"] if "similar" in e else []),
        "",
        "| Entities by type | Count |", "|---|---|",
        *[f"| {t} | {c} |" for t, c in sorted(stats["entities_by_type"].items())],
        "",
        "| Degree | min | median | mean | max |", "|---|---|---|---|---|",
        f"| items per entity | {ed['min']} | {ed['median']} | {ed['mean']} | {ed['max']} |",
        f"| entities per item | {idg['min']} | {idg['median']} | {idg['mean']} | {idg['max']} |",
        "",
        f"- Entities mentioned by one item only: {ed['singletons']} of {n['entity']}"
        f" ({100 * ed['singletons'] / max(n['entity'], 1):.0f}%); entities seen in more than one source: {ed['multi_source']}",
        f"- Items without entities: {idg['items_without_entities']}",
        f"- Item pairs sharing at least one entity: {lk['item_pairs']} ({lk['cross_source_pairs']} across sources);"
        f" items with such a link: {lk['items_with_a_link']} of {n['item']}; largest linked group: {lk['largest_component']} items",
        f"- Whole graph: {stats['full_graph']['connected_components']} connected component(s), density {stats['full_graph']['density']}",
        "",
        *_v1_markdown(stats),
        "| Top entities | Type | Items | Sources |", "|---|---|---|---|",
        *[f"| {t['name']} | {t['type']} | {t['items']} | {t['sources']} |" for t in stats["top_entities"]],
        "",
        "| Items per source | Count |", "|---|---|",
        *[f"| {s} | {c} |" for s, c in stats["items_per_source"].items()],
    ]
    return "\n".join(lines) + "\n"


def _v1_markdown(stats: dict) -> list[str]:
    n = stats["nodes"]["item"]
    lines = ["| Items with no other item one hop away, via | Items | Share |", "|---|---:|---:|"]
    lines += [f"| {k} | {v} | {v / max(n, 1):.1%} |" for k, v in stats["isolated_items"].items()]
    lines.append("")
    if "similar" in stats:
        s = stats["similar"]
        q, kq = s["edge_cosine"], s.get("kth_neighbour_cosine") or {}
        lines += [f"- `similar`: k = {s.get('k')}, minimum cosine {s.get('min_cosine')}; degree min {s['degree']['min']}, "
                  f"median {s['degree']['median']}, max {s['degree']['max']}; {s['cross_source_pairs']} of "
                  f"{stats['edges']['similar']} pairs across sources",
                  f"- Cosine of kept `similar` edges: " + ", ".join(f"{k} {v}" for k, v in q.items()),
                  f"- Cosine of each item's k-th nearest item (before the minimum): " + ", ".join(f"{k} {v}" for k, v in kq.items()),
                  ""]
    if "topics" in stats:
        t = stats["topics"]
        lines += ["| Topic | Items |", "|---|---:|",
                  *[f"| {k} | {v} |" for k, v in sorted(t["items_per_topic"].items(), key=lambda kv: (-kv[1], kv[0]))],
                  "", "Topics per item: " + ", ".join(f"{k}: {v}" for k, v in t["topics_per_item"].items()), ""]
    if stats.get("dropped_hub_entities"):
        lines += ["Dropped hub entities: " + ", ".join(f"{e['name']} ({e['items']})" for e in stats["dropped_hub_entities"]), ""]
    return lines


# ---------------------------------------------------------------- figures

# Validated categorical slots 1-3 (dataviz reference palette, light mode). Node types also
# differ by marker shape, because slot 3 is below 3:1 contrast on the white surface.
COLORS = {"item": "#2a78d6", "source": "#eb6834", "entity": "#1baf7a", "topic": "#8a5cd1"}
SHAPES = {"item": "o", "source": "s", "entity": "^", "topic": "D"}
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
TOPIC_INK = "#5b3a99"  # darker shade of the topic color, for labels (contrast on white)


def _spread_labels(fig, ax, texts: list, pad: float = 2.0, rounds: int = 200) -> None:
    """Push overlapping labels apart vertically (deterministic; no extra dependency)."""
    if len(texts) < 2:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for _ in range(rounds):
        boxes = [t.get_window_extent(renderer).expanded(1.0, 1.0) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = boxes[i], boxes[j]
                if a.x1 < b.x0 or b.x1 < a.x0 or a.y1 < b.y0 or b.y1 < a.y0:
                    continue
                overlap = min(a.y1, b.y1) - max(a.y0, b.y0) + pad
                lower, upper = (i, j) if (a.y0 + a.y1) <= (b.y0 + b.y1) else (j, i)
                for k, sign in ((lower, -1), (upper, 1)):
                    x, y = texts[k].get_position()
                    px, py = ax.transData.transform((x, y))
                    texts[k].set_position(to_data.transform((px, py + sign * overlap / 2)))
                boxes[i] = texts[i].get_window_extent(renderer)
                boxes[j] = texts[j].get_window_extent(renderer)
                moved = True
        if not moved:
            break


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


DEGREE_EDGES = [1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def degree_bins(hist: dict[int, int]) -> list[tuple[str, int]]:
    """Degrees in widening bins (1, 2, 3, 4, 5–9, 10–19, 20–49, ...) with their counts; empty bins
    at either end left out; the last bin ends at the largest degree."""
    top = max(hist, default=0)
    edges = [e for e in DEGREE_EDGES if e <= top] + [top + 1]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        last = hi - 1
        out.append((str(lo) if last == lo else f"{lo}–{last}", sum(v for k, v in hist.items() if lo <= k <= last)))
    while out and not out[0][1]:
        out.pop(0)
    while out and not out[-1][1]:
        out.pop()
    return out


def plot_degrees(stats: dict, path: Path, version: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = {int(k): v for k, v in stats["entity_degree"]["histogram"].items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), facecolor="white", gridspec_kw={"width_ratios": (1.15, 1)})
    # Binned: one bar per degree made bars about a pixel wide once degrees reach the hundreds (v1:
    # 398), and their white edges hid them.
    bins = degree_bins(hist)
    a1.bar(range(len(bins)), [n for _, n in bins], width=0.75, color=COLORS["entity"])
    a1.set_xticks(range(len(bins)), [label for label, _ in bins])
    for k, (_, n) in enumerate(bins):
        if n:
            a1.annotate(str(n), (k, n), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=INK_MUTED)
    a1.set_yscale("log")
    a1.set_ylim(0.7, max((n for _, n in bins), default=1) * 2.5)  # room for the counts
    a1.set_xlabel("Items mentioning the entity", color=INK)
    a1.set_ylabel("Entities (log scale)", color=INK)
    a1.set_title("How many items each entity connects", color=INK, fontsize=11, loc="left")
    _style(a1)
    a1.tick_params(axis="x", labelsize=8)

    # Cap the x axis at CAP: one long contributor list (185 entities) would squash the rest.
    CAP = 60
    item_deg = stats["_item_degrees"]
    over = [d for d in item_deg if d >= CAP]
    a2.hist([min(d, CAP) for d in item_deg], bins=range(0, CAP + 6, 5), color=COLORS["item"], edgecolor="white", linewidth=2)
    a2.set_xticks(list(range(0, CAP, 10)) + [CAP])
    a2.set_xticklabels([str(t) for t in range(0, CAP, 10)] + [f"{CAP}+"])
    if over:
        a2.annotate(f"{len(over)} item(s) with {', '.join(map(str, sorted(over)))}", xy=(CAP + 2.5, 1), xytext=(CAP - 22, 5),
                    color=INK_MUTED, fontsize=8, arrowprops={"arrowstyle": "-", "color": INK_MUTED, "linewidth": 0.8})
    a2.set_xlabel("Entities per item", color=INK)
    a2.set_ylabel("Items", color=INK)
    a2.set_title("How many entities each item mentions", color=INK, fontsize=11, loc="left")
    _style(a2)

    fig.suptitle(f"Graph {version}: degree distributions", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_network(data: HeteroData, nodes: dict, path: Path, seed: int, version: str) -> None:
    """v0: items, sources, and entities shared by 2+ items. v1 (with topics): items, sources and
    topics; entities and similar edges are left out to keep it readable (they are in the GEXF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    use_topics = ABOUT in data.edge_types
    third, rel = ("topic", ABOUT) if use_topics else ("entity", MENTIONS)
    src, dst = _pairs(data, rel)
    deg = Counter(dst)
    shown = set(deg) if use_topics else {e for e, d in deg.items() if d >= 2}
    g = nx.Graph()
    fs, fd = data[FROM].edge_index.tolist()
    g.add_edges_from((("item", a), ("source", b)) for a, b in zip(fs, fd))
    g.add_edges_from((("item", a), (third, b)) for a, b in zip(src, dst) if b in shown)
    pos = nx.spring_layout(g, seed=seed, k=0.6 if not use_topics else 1.5 / max(len(g), 1) ** 0.5, iterations=300)

    fig, ax = plt.subplots(figsize=(11, 8.5) if not use_topics else (13, 10), facecolor="white")
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=GRID, width=0.8 if not use_topics else 0.3)
    n_items = data["item"].num_nodes
    for kind in (third, "item", "source"):
        nl = [n for n in g.nodes if n[0] == kind]
        if kind == third:
            size = [30 + (25 if not use_topics else 400 / max(n_items, 1) * 10) * deg[n[1]] for n in nl]
        else:
            size = {"item": 40 if not use_topics else 8, "source": 220}[kind]
        nx.draw_networkx_nodes(g, pos, nodelist=nl, ax=ax, node_color=COLORS[kind], node_shape=SHAPES[kind],
                               node_size=size, edgecolors="white", linewidths=1.0 if not use_topics else 0.4)
    # Source labels below their node (bold), entity/topic labels above, so the two don't collide;
    # a white halo keeps them readable over edges, and overlapping labels are pushed apart.
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    ys = [p[1] for p in pos.values()]
    dy = 0.025 * (max(ys) - min(ys) or 1)
    texts = []
    for n, s in enumerate(nodes["source"]):
        if ("source", n) in g:
            x, y = pos[("source", n)]
            texts.append(ax.text(x, y - 1.6 * dy, s["id"], ha="center", va="top", fontsize=8 if not use_topics else 7,
                                 fontweight="bold", color=INK, path_effects=halo, zorder=5))
    for e, d in deg.items():
        if use_topics or d >= 4:
            x, y = pos[(third, e)]
            texts.append(ax.text(x, y + dy, nodes[third][e].get("name", nodes[third][e]["id"]), ha="center", va="bottom",
                                 fontsize=7.5 if not use_topics else 7, color=TOPIC_INK if use_topics else INK_MUTED,
                                 fontstyle="italic" if use_topics else "normal", path_effects=halo, zorder=5))
    _spread_labels(fig, ax, texts)

    third_label = "topic (size = items)" if use_topics else "entity shared by 2+ items"
    legend = [Line2D([0], [0], marker=SHAPES[k], color="white", markerfacecolor=COLORS[k], markersize=9, label=lbl)
              for k, lbl in [("item", "item"), ("source", "source (feed)"), (third, third_label)]]
    ax.legend(handles=legend, loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    st = Counter(n[0] for n in g.nodes)
    title = (f"Graph {version}: {st['item']} items, {st['source']} sources, {st['topic']} topics"
             f" (entities and similar edges not shown)" if use_topics else
             f"Graph {version}: {st['item']} items, {st['source']} sources, {st['entity']} shared entities"
             f" (entities in only one item not shown; labels on entities in 4+ items)")
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- export


def _hex_to_viz(hex_color: str) -> dict:
    h = hex_color.lstrip("#")
    return {"r": int(h[0:2], 16), "g": int(h[2:4], 16), "b": int(h[4:6], 16), "a": 1.0}


def to_networkx(data: HeteroData, nodes: dict, seed: int, layout: bool = True) -> nx.Graph:
    """Undirected networkx graph with every node and edge, labels and attributes for browsing.

    Node ids: "item:<item_id>", "source:<id>", "entity:<entity_id>". Attributes (all strings or
    ints, as GEXF needs): node_type, label, source_id, entity_type, published_at, url, degree.
    Gephi styling: color by node type, size by degree, starting positions from a seeded layout."""
    g = nx.Graph()
    for i in nodes["item"]:
        g.add_node(f"item:{i['id']}", label=i["title"], node_type="item", source_id=i["source_id"],
                   entity_type="", published_at=i["published_at"] or "", url=i.get("url") or "",
                   split=i.get("split", ""))
    for s in nodes["source"]:
        g.add_node(f"source:{s['id']}", label=s["name"], node_type="source", source_id=s["id"],
                   entity_type="", published_at="", url="")
    for e in nodes["entity"]:
        g.add_node(f"entity:{e['id']}", label=e["name"], node_type="entity", source_id="",
                   entity_type=e["type"], published_at="", url="")
    items, sources, ents = nodes["item"], nodes["source"], nodes["entity"]
    for a, b in zip(*data[FROM].edge_index.tolist()):
        g.add_edge(f"item:{items[a]['id']}", f"source:{sources[b]['id']}", relation="from")
    for a, b in zip(*data[MENTIONS].edge_index.tolist()):
        g.add_edge(f"item:{items[a]['id']}", f"entity:{ents[b]['id']}", relation="mentions")
    for t in nodes.get("topic", []):
        g.add_node(f"topic:{t['id']}", label=t["id"], node_type="topic", source_id="", entity_type="",
                   published_at="", url="")
    if ABOUT in data.edge_types:
        for (a, b), w in zip(zip(*_pairs(data, ABOUT)), data[ABOUT].edge_weight.tolist()):
            g.add_edge(f"item:{items[a]['id']}", f"topic:{nodes['topic'][b]['id']}", relation="about", weight=float(w))
    if SIMILAR in data.edge_types:
        for (a, b), w in zip(zip(*_pairs(data, SIMILAR)), data[SIMILAR].edge_weight.tolist()):
            g.add_edge(f"item:{items[a]['id']}", f"item:{items[b]['id']}", relation="similar", weight=float(w))

    pos = nx.spring_layout(g, seed=seed, k=0.6 / max(len(g), 1) ** 0.5 * 6, iterations=300) if len(g) and layout else {}
    for n, attrs in g.nodes(data=True):
        deg = g.degree(n)
        attrs["degree"] = deg
        size = {"item": 6.0, "source": 20.0, "topic": 12.0}.get(attrs["node_type"], 3.0 + 3.0 * deg)
        x, y = pos.get(n, (0.0, 0.0))
        attrs["viz"] = {"color": _hex_to_viz(COLORS[attrs["node_type"]]), "size": size,
                        "position": {"x": float(x) * 1000, "y": float(y) * 1000, "z": 0.0}}
    return g


def export_gexf(data: HeteroData, nodes: dict, path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_gexf(to_networkx(data, nodes, seed), path)


# ---------------------------------------------------------------- run


def build_from_config(cfg: dict, items_path: Path | None = None, entities_path: Path | None = None,
                      feeds_path: Path | None = None) -> tuple[HeteroData, dict]:
    """Build the graph described by config/graph.yml (used by main and the statistics notebook).
    Paths: the arguments, else `items_file` / `entities_file` / `feeds_file` in the config (set by
    run_all.py for a rerun in its own folder), else the usual files under data/ and config/."""
    items_path = Path(items_path or cfg.get("items_file", "data/items.jsonl"))
    entities_path = Path(entities_path or cfg.get("entities_file", "data/enrichment/entities.jsonl"))
    feeds_path = Path(feeds_path or cfg.get("feeds_file", "config/feeds.yml"))
    extra: dict = {"max_entity_share": cfg.get("max_entity_share")}
    if cfg.get("split_file"):
        from pnews.exclude import load_exclusions
        excluded = load_exclusions(Path(cfg["exclude_file"]) if cfg.get("exclude_file") else None)
        extra["split"] = {r["item_id"]: r["split"] for r in load_jsonl(Path(cfg["split_file"]))
                          if r["item_id"] not in excluded}
        extra["excluded"] = len(excluded)
    if cfg.get("topics_file"):
        from pnews.topics import load_topics
        extra["topic_rows"] = load_jsonl(Path(cfg["topics_file"]))
        extra["topic_list"] = load_topics(Path(cfg["topic_list"]))["topics"]
    if cfg.get("embed_config"):
        from pnews.embed import load_config as load_embed_config, load_embeddings
        ecfg = load_embed_config(Path(cfg["embed_config"]))
        extra["embeddings"] = load_embeddings(Path(cfg.get("embed_dir", "data/embeddings")), ecfg["version"])
        extra["similar"] = cfg.get("similar")
    n_excluded = extra.pop("excluded", 0)
    data, nodes = build_graph(load_items(items_path), load_jsonl(entities_path), load_feeds(feeds_path),
                              cfg.get("min_entity_items", 1), **extra)
    nodes["excluded_items"] = n_excluded
    return data, nodes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/graph.yml"))
    ap.add_argument("--feeds", type=Path, default=None, help="default: feeds_file in the config, else config/feeds.yml")
    ap.add_argument("--items", type=Path, default=None, help="default: items_file in the config, else data/items.jsonl")
    ap.add_argument("--entities", type=Path, default=None,
                    help="default: entities_file in the config, else data/enrichment/entities.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("data/graphs"))
    ap.add_argument("--report-dir", type=Path, default=Path("report"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    version = cfg["version"]
    data, nodes = build_from_config(cfg, args.items, args.entities, args.feeds)
    stats = compute_stats(data, nodes)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ToUndirected()(data), args.out_dir / f"graph_{version}.pt")
    (args.out_dir / f"graph_{version}_nodes.json").write_text(json.dumps(nodes, ensure_ascii=False, indent=1), encoding="utf-8")

    tables = args.report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"graph_{version}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (tables / f"graph_{version}_stats.md").write_text(stats_markdown(stats, version), encoding="utf-8")

    src = data[MENTIONS].edge_index[0].tolist() if data[MENTIONS].edge_index.numel() else []
    item_deg = Counter(src)
    plot_degrees({**stats, "_item_degrees": [item_deg.get(n, 0) for n in range(stats["nodes"]["item"])]},
                 args.report_dir / "figures" / f"graph_{version}_degree.png", version)
    plot_network(data, nodes, args.report_dir / "figures" / f"graph_{version}_network.png", cfg["seed"], version)
    export_gexf(data, nodes, args.out_dir / f"graph_{version}.gexf", cfg["seed"])

    print(stats_markdown(stats, version))
    print(f"saved {args.out_dir / f'graph_{version}.pt'}, {args.out_dir / f'graph_{version}.gexf'}"
          f" and figures/tables under {args.report_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
