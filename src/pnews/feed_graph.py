"""Graph tab of the feed app (experimental extension; not part of results_v1).

The feed graph (graph v1's items plus the new feed items, with their sources, topics, entities and
`similar` edges) drawn with pyvis (vis-network), interactive: drag, zoom, hover for details,
click a node to highlight its neighbours.

The layout is the slow part (~45 s for ~5,000 nodes), so it is computed once per feed snapshot
(at the end of every fetch and train, or on first view) with a seeded spring layout and saved in
data/feed/graph.json. The page then only filters that saved graph and colours items by the
reader's latest rating, so filters never move nodes. Nothing here is read by any model.

For Gephi, the saved graph can be written as GEXF (every node and edge, the saved layout, the
tab's colours, the reader's latest rating as an attribute); it only reads saved files:
    uv run python -m pnews.feed_graph     # data/feed/graph.json -> data/feed/graph_feed.gexf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import networkx as nx

from pnews import graph

NODE_COLORS = {"source": "#eb6834", "topic": "#8a5cd1", "entity": "#c9a227"}
NODE_SHAPES = {"item": "dot", "source": "dot", "topic": "dot", "entity": "dot"}  # all circles; colour tells them apart
# Items: the reader's latest rating, else whether the item is new (in the feed) or one of v1's items.
ITEM_COLORS = {"more_like_this": "#2e7d32", "neutral": "#6b6a64", "show_less": "#c53948",
               "new": "#2a78d6", "v1": "#a9c8ef"}
ITEM_LEGEND = {"more_like_this": "you: more like this", "neutral": "you: neutral", "show_less": "you: show less",
               "new": "new item, not rated", "v1": "v1 item, not rated by you"}
EDGE_COLORS = {"from": "#d9d8d3", "mentions": "#e4e3df", "about": "#d9cdef", "similar": "#a9c8ef"}
TYPES = ("item", "source", "topic", "entity")
LAYOUT_SCALE = 2500.0  # saved spring-layout coordinates (about -1..1) to screen units, in the tab and the GEXF


def view_path(cfg: dict) -> Path:
    return Path(cfg["feed_dir"]) / "graph.json"


def build_view(hetero, nodes: dict, new_ids: list[str], feeds: dict[str, str], built_at: str,
               seed: int, iterations: int) -> dict:
    """Every node and edge of the feed graph with a seeded layout (no labels, no ratings)."""
    g = graph.to_networkx(hetero, nodes, seed, layout=False)
    # Spacing as in graph v1's network figure (pnews.graph.to_networkx): k = 3.6 / sqrt(n).
    pos = nx.spring_layout(g, seed=seed, k=3.6 / max(len(g), 1) ** 0.5, iterations=iterations) if len(g) else {}
    new = set(new_ids)
    index = {n: k for k, n in enumerate(g.nodes)}
    rows = []
    for n, a in g.nodes(data=True):
        kind, key = n.split(":", 1)
        x, y = pos.get(n, (0.0, 0.0))
        row = {"id": key, "type": kind, "label": a["label"], "x": round(float(x), 5), "y": round(float(y), 5),
               "degree": g.degree(n)}
        if kind == "item":
            row.update(source=feeds.get(a["source_id"], a["source_id"]), published=(a["published_at"] or "")[:10],
                       url=a["url"], new=key in new)
        elif kind == "entity":
            row["entity_type"] = a["entity_type"]
        rows.append(row)
    edges = [[index[u], index[v], a["relation"]] for u, v, a in g.edges(data=True)]
    return {"built_at": built_at, "seed": seed, "iterations": iterations, "nodes": rows, "edges": edges}


def write_view(cfg: dict, view: dict) -> Path:
    out = view_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    return out


def load_view(cfg: dict) -> dict | None:
    p = view_path(cfg)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def item_status(row: dict, ratings: dict[str, str]) -> str:
    return ratings.get(row["id"]) or ("new" if row.get("new") else "v1")


def select(view: dict, ratings: dict[str, str], *, min_entity_items: int, types: set[str],
           similar: bool, items: str = "all") -> tuple[list[int], list[list]]:
    """Node indexes and edges to draw. `items`: all, new (feed items) or rated (by the reader).
    Entities need at least `min_entity_items` items in the whole graph (their degree: entities
    link only to items) and at least one drawn edge; sources and topics are kept while shown."""
    nodes = view["nodes"]

    def keep(r: dict) -> bool:
        if r["type"] not in types:
            return False
        if r["type"] == "entity":
            return r["degree"] >= min_entity_items
        if r["type"] == "item":
            return items == "all" or (items == "new" and r.get("new")) or (items == "rated" and r["id"] in ratings)
        return True

    kept = {k for k, r in enumerate(nodes) if keep(r)}
    edges = [e for e in view["edges"] if e[0] in kept and e[1] in kept and (similar or e[2] != "similar")]
    linked = {k for e in edges for k in e[:2]}
    kept = {k for k in kept if nodes[k]["type"] != "entity" or k in linked}
    edges = [e for e in edges if e[0] in kept and e[1] in kept]
    return sorted(kept), edges


def _size(r: dict, status: str = "") -> float:
    """Node size as drawn in the tab: rated items larger than unrated ones, entities and topics by degree."""
    kind = r["type"]
    if kind == "item":
        return 7.0 if status in ("new", "v1") else 10.0
    if kind == "entity":
        return 4 + 2 * math.sqrt(r["degree"])
    return 18.0 if kind == "source" else 10 + math.sqrt(r["degree"])


def _node(r: dict, ratings: dict[str, str], label_entities: int, scale: float) -> dict:
    kind = r["type"]
    out = {"id": f"{kind}:{r['id']}", "shape": NODE_SHAPES[kind], "x": r["x"] * scale, "y": r["y"] * scale,
           "physics": False, "borderWidth": 0}
    if kind == "item":
        status = item_status(r, ratings)
        out.update(color=ITEM_COLORS[status], size=_size(r, status), label=" ",
                   title=f"{r['label']}\n{r['source']} · {r['published']}\n{ITEM_LEGEND[status]}")
    elif kind == "entity":
        out.update(color=NODE_COLORS["entity"], size=_size(r),
                   label=r["label"] if r["degree"] >= label_entities else " ",
                   title=f"{r['label']} ({r['entity_type']})\nmentioned in {r['degree']} items",
                   font={"size": 14, "color": "#6b6a64"})
    else:
        out.update(color=NODE_COLORS[kind], size=_size(r),
                   label=r["label"], title=f"{kind}: {r['label']}\n{r['degree']} items",
                   font={"size": 26 if kind == "source" else 22, "color": "#1f1f1e" if kind == "source" else "#5b3a99"})
    return out


def to_html(view: dict, ratings: dict[str, str], kept: list[int], edges: list[list], *, height: int = 750,
            label_entities: int = 30, scale: float = LAYOUT_SCALE) -> str:
    """A self-contained HTML page (vis-network inlined, works offline). Node and edge lists are
    filled directly: pyvis' add_edge checks every existing edge, too slow for ~20,000 edges."""
    from pyvis.network import Network

    net = Network(height=f"{height}px", width="100%", cdn_resources="in_line")
    rows = view["nodes"]
    net.nodes = [_node(rows[k], ratings, label_entities, scale) for k in kept]
    net.node_ids = [n["id"] for n in net.nodes]
    net.node_map = {n["id"]: n for n in net.nodes}
    ident = lambda k: f"{rows[k]['type']}:{rows[k]['id']}"
    net.edges = [{"from": ident(a), "to": ident(b), "color": EDGE_COLORS[rel], "width": 0.5} for a, b, rel in edges]
    net.set_options(json.dumps({
        "physics": {"enabled": False},
        "edges": {"smooth": False, "selectionWidth": 2},
        "interaction": {"hover": True, "tooltipDelay": 80, "hideEdgesOnDrag": True, "hideEdgesOnZoom": True},
    }))
    return net.generate_html().replace("</body>", FOCUS_SCRIPT + "</body>", 1)


# Click a node: only it and its neighbours stay (the rest is hidden) and the view zooms to them;
# click a neighbour to move on; click empty space to bring everything back.
FOCUS_SCRIPT = """<script>
(function attach() {
  if (typeof network === "undefined" || !network) { return setTimeout(attach, 100); }
  var all = nodes.getIds(), focused = false;
  network.on("click", function (params) {
    if (params.nodes.length) {
      var id = params.nodes[0], keep = new Set(network.getConnectedNodes(id));
      keep.add(id);
      nodes.update(all.map(function (n) { return {id: n, hidden: !keep.has(n)}; }));
      network.fit({nodes: Array.from(keep), animation: {duration: 300}});
      focused = true;
    } else if (focused) {
      nodes.update(all.map(function (n) { return {id: n, hidden: false}; }));
      network.fit({animation: {duration: 300}});
      focused = false;
    }
  });
})();
</script>
"""


# ---------------------------------------------------------------- GEXF for Gephi


def to_gexf_graph(view: dict, ratings: dict[str, str], *, scale: float = LAYOUT_SCALE) -> nx.Graph:
    """The whole saved graph (no filters) as the tab draws it: the saved layout, the tab's colours
    and sizes (items by the reader's latest rating, else new / v1 item). Node attributes: node_type,
    label, source, published_at, url, new, rating (the reader's latest, "" if unrated), status (the
    colour key: a rating, new or v1), entity_type, degree; edges carry relation. No edge weights:
    the saved graph does not keep them."""
    g = nx.Graph()
    rows = view["nodes"]
    ident = [f"{r['type']}:{r['id']}" for r in rows]
    for n, r in zip(ident, rows):
        kind = r["type"]
        status = item_status(r, ratings) if kind == "item" else ""
        color = ITEM_COLORS[status] if kind == "item" else NODE_COLORS[kind]
        g.add_node(n, label=r["label"], node_type=kind, source=r.get("source", ""),
                   published_at=r.get("published", ""), url=r.get("url", ""), new=bool(r.get("new", False)),
                   rating=ratings.get(r["id"], "") if kind == "item" else "", status=status,
                   entity_type=r.get("entity_type", ""), degree=int(r["degree"]),
                   # Gephi's y axis points up, the tab's (vis-network) down: flipped so both look the same.
                   viz={"color": graph._hex_to_viz(color), "size": _size(r, status),
                        "position": {"x": r["x"] * scale, "y": -r["y"] * scale, "z": 0.0}})
    for a, b, rel in view["edges"]:
        g.add_edge(ident[a], ident[b], relation=rel,
                   viz={"color": graph._hex_to_viz(EDGE_COLORS[rel]), "thickness": 0.5})
    return g


def export_gexf(view: dict, ratings: dict[str, str], path: Path) -> nx.Graph:
    g = to_gexf_graph(view, ratings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    nx.write_gexf(g, tmp)
    tmp.replace(path)
    return g


def main(argv: list[str] | None = None) -> int:
    from collections import Counter

    from pnews import feed

    ap = argparse.ArgumentParser(description="Write the feed app's saved graph (data/feed/graph.json) as GEXF "
                                             "for Gephi; reads saved files only")
    ap.add_argument("--config", type=Path, default=Path("config/feed.yml"))
    ap.add_argument("--out", type=Path, help="default: graph_feed.gexf next to graph.json")
    args = ap.parse_args(argv)
    cfg = feed.load_config(args.config)
    view = load_view(cfg)
    if view is None:
        print(f"no saved graph at {view_path(cfg)}: run `pnews.feed fetch` or open the Graph tab first", file=sys.stderr)
        return 1
    snap = feed.load_snapshot(cfg)
    if snap and snap["built_at"] != view["built_at"]:
        print(f"note: the saved graph ({view['built_at']}) is older than the feed snapshot ({snap['built_at']}); "
              "open the Graph tab to lay out the current one", file=sys.stderr)
    ratings = {iid: r["rating"] for iid, r in feed.reader_ratings(cfg).items()}
    out = args.out or view_path(cfg).with_name("graph_feed.gexf")
    g = export_gexf(view, ratings, out)
    types = Counter(a["node_type"] for _, a in g.nodes(data=True))
    status = Counter(a["status"] for _, a in g.nodes(data=True) if a["node_type"] == "item")
    relations = Counter(a["relation"] for *_, a in g.edges(data=True))
    print(f"saved {out}: graph built {view['built_at']}, {g.number_of_nodes():,} nodes "
          f"({', '.join(f'{v:,} {k}' for k, v in types.most_common())}), {g.number_of_edges():,} edges "
          f"({', '.join(f'{v:,} {k}' for k, v in relations.most_common())})")
    print(f"items by colour: {', '.join(f'{v:,} {k}' for k, v in status.most_common())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
