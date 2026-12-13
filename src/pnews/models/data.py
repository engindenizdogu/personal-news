"""Inputs for every model, taken from graph v1: item order, split masks, labels, flat features.

Labels:
    y          persona label, 1 = more_like_this (training on train, tuning on validation)
    reader_y   the reader's rating on test items, 1 = more_like_this; -1 elsewhere (main test labels)
Labels never enter features: `features` and the graph come from `graph.build_from_config`,
which reads no labels or ratings.

Flat feature sets for the non-graph baselines:
    emb             the item embedding (768)
    emb_src_topics  embedding + source one-hot + topic multi-hot (the item's 1-3 topics)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from pnews import graph

SPLITS = ("train", "validation", "test")


@dataclass
class ModelData:
    item_ids: list[str]
    source_ids: list[str]
    masks: dict[str, np.ndarray]            # split -> bool over items
    y: np.ndarray                           # persona label, binary
    persona_label: list[str]                # persona label, 3 classes (reference row only)
    persona_prob: np.ndarray                # persona P(more_like_this) (reference row only)
    reader_y: np.ndarray                    # reader rating on test items, binary; -1 elsewhere
    features: dict[str, np.ndarray]         # flat features per set, rows = items
    hetero: HeteroData                      # undirected graph (reverse edges added), no labels
    similar_edge_index: np.ndarray          # item-item, both directions
    similar_weight: np.ndarray
    info: dict = field(default_factory=dict)
    weight: np.ndarray | None = None        # per-item training weight (feed app: reader vs. persona); None = equal


    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def prepare(hetero: HeteroData, nodes: dict, persona_rows: list[dict], ratings: dict[str, dict],
            positive: str = "more_like_this") -> ModelData:
    """Build ModelData from a graph with forward edges (build_graph output) and label rows."""
    items = nodes["item"]
    ids = [i["id"] for i in items]
    if any("split" not in i for i in items):
        raise ValueError("the graph has no split; models need a v1 graph (split_file in config/graph.yml)")
    masks = {s: np.array([i["split"] == s for i in items]) for s in SPLITS}

    persona = {r["item_id"]: r for r in persona_rows if r.get("label")}
    missing = [i for i in ids if i not in persona]
    if missing:
        raise ValueError(f"{len(missing)} graph items have no persona label (first: {missing[0]})")
    persona_label = [persona[i]["label"] for i in ids]
    y = np.array([lab == positive for lab in persona_label], dtype=int)
    persona_prob = np.array([persona[i]["probs"][positive] for i in ids], dtype=float)
    reader_y = np.array([int(ratings[i]["rating"] == positive) if (m and i in ratings) else -1
                         for i, m in zip(ids, masks["test"])], dtype=int)

    und, features, sim_ei, sim_w = flat_features(hetero)
    return ModelData(item_ids=ids, source_ids=[i["source_id"] for i in items], masks=masks, y=y,
                     persona_label=persona_label, persona_prob=persona_prob, reader_y=reader_y,
                     features=features, hetero=und, similar_edge_index=sim_ei, similar_weight=sim_w,
                     info={"excluded_items": nodes.get("excluded_items", 0),
                           "nodes": nodes})  # names and metadata per node, for explanations (no labels)


def flat_features(hetero: HeteroData) -> tuple[HeteroData, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """(undirected graph, flat feature sets, similar edge index and weights) from a graph with
    forward edges. No labels involved."""
    und = ToUndirected()(hetero)
    emb = hetero["item"].x.numpy().astype(np.float32)
    n = hetero["item"].num_nodes
    src = np.zeros((n, hetero["source"].num_nodes), dtype=np.float32)
    a, b = hetero[graph.FROM].edge_index.numpy()
    src[a, b] = 1.0
    features = {"emb": emb}
    if graph.ABOUT in hetero.edge_types:
        top = np.zeros((n, hetero["topic"].num_nodes), dtype=np.float32)
        a, b = hetero[graph.ABOUT].edge_index.numpy()
        top[a, b] = 1.0
        features["emb_src_topics"] = np.hstack([emb, src, top])
    if graph.SIMILAR in und.edge_types:
        sim_ei = und[graph.SIMILAR].edge_index.numpy()
        sim_w = und[graph.SIMILAR].edge_weight.numpy()
    else:
        sim_ei, sim_w = np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.float32)
    return und, features, sim_ei, sim_w


def load(cfg: dict) -> ModelData:
    """Build the graph from cfg["graph_config"] and attach labels (paths in config/models.yml)."""
    import yaml

    from pnews import rating

    gcfg = yaml.safe_load(Path(cfg["graph_config"]).read_text(encoding="utf-8"))
    hetero, nodes = graph.build_from_config(gcfg)
    rcfg = rating.load_config(Path(cfg["rating_config"]))
    data = prepare(hetero, nodes, graph.load_jsonl(Path(cfg["labels"])),
                   rating.load_ratings(Path(rcfg["ratings_file"])), cfg.get("positive", "more_like_this"))
    data.info["graph_version"] = gcfg["version"]
    return data


def to_torch_graph(hetero: HeteroData, drop_relations: list[str] | None = None) -> dict:
    """One graph of all node types for GCN / TransformerConv. Items come first, so item k is
    node k. Returns per-type features, edge_index, edge_type ids and their names.

    drop_relations: relation names to leave out (e.g. ["similar"], ["mentions"]); the reverse
    relation ("rev_mentions") goes with it."""
    drop = set(drop_relations or [])
    order = ["item"] + [t for t in ("source", "entity", "topic") if t in hetero.node_types]
    offset, start = {}, 0
    for t in order:
        offset[t] = start
        start += hetero[t].num_nodes
    names, parts, types = [], [], []
    for et in sorted(hetero.edge_types, key=lambda e: (e[1].removeprefix("rev_"), e[1].startswith("rev_"), e)):
        s, rel, d = et
        if rel.removeprefix("rev_") in drop:
            continue
        ei = hetero[et].edge_index
        parts.append(torch.stack([ei[0] + offset[s], ei[1] + offset[d]]))
        types.append(torch.full((ei.size(1),), len(names), dtype=torch.long))
        names.append(f"{s}-{rel}-{d}")
    edge_index = torch.cat(parts, dim=1) if parts else torch.zeros((2, 0), dtype=torch.long)
    edge_type = torch.cat(types) if types else torch.zeros(0, dtype=torch.long)
    xs = {t: hetero[t].x.float() for t in order}
    return {"order": order, "xs": xs, "edge_index": edge_index, "edge_type": edge_type, "edge_type_names": names,
            "n_items": hetero["item"].num_nodes, "num_nodes": start}
