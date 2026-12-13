"""Report figures that no pipeline stage draws (for report/main.tex).

    uv run python report/make_figures.py

Reads report/tables/results_v1.json, the feed app's rating files (through pnews.feed) and the feed
graph's saved layout (data/feed/graph.json) and writes three PDFs to report/figures/:
results_v1_prauc.pdf (test PR-AUC of every model against the reader's ratings and the persona
labels), feed_versions.pdf (share of shown items the reader liked, per feed round and slot; the code
calls a round a window) and feed_graph.pdf (the feed app's Graph tab in its default view, drawn for
print; skipped without the saved layout). Nothing is retrained or rescored. The report
is written in the first person (the author is the reader), so the labels say "my ratings".
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pnews import feed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

# Chart ink and the first two categorical slots of the validated default palette (dataviz skill).
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a6a6a6"
WIDTH = 3.3  # inches: one column of the report

# E = text embedding, S = source, T = topics, G = graph (message passing or propagation).
MODELS = {
    "source_only": "Source only",
    "logreg_emb": "Logistic regression (E)",
    "logreg_emb_src_topics": "Logistic regression (E+S+T)",
    "random_forest_emb": "Random forest (E)",
    "random_forest_emb_src_topics": "Random forest (E+S+T)",
    "gradient_boosting_emb": "Gradient boosting (E)",
    "gradient_boosting_emb_src_topics": "Gradient boosting (E+S+T)",
    "label_propagation": "Label propagation (G)",
    "mlp": "MLP (E)",
    "gcn": "GCN (G)",
    "transformer": "TransformerConv (G)",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def results_figure() -> Path:
    res = json.loads((ROOT / "report/tables/results_v1.json").read_text(encoding="utf-8"))
    ref = res["persona_reference"]
    rows = []
    for key, label in MODELS.items():
        test = res["models"][key]["test"]
        rows.append((label, test["reader"]["pr_auc"][0], test["persona"]["pr_auc"][0]))
    rows.sort(key=lambda r: r[1], reverse=True)  # best against the reader at the top
    chance = ref["positives"] / ref["n"]

    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    for x, label in ((chance, f"chance {chance:.2f}"), (ref["pr_auc"], f"persona labels {ref['pr_auc']:.2f}")):
        ax.axvline(x, color=TEXT2, lw=0.6, zorder=0)
        ax.text(x + 0.008, -1.05, label, ha="left", va="center", fontsize=6, color=TEXT2)
    for i, (label, reader, persona) in enumerate(rows):
        ax.plot([reader, persona], [i, i], color=AXIS, lw=1.0, zorder=1, solid_capstyle="round")
        ax.scatter(reader, i, s=24, color=BLUE, edgecolors="white", linewidths=1.0, zorder=3)
        ax.scatter(persona, i, s=24, color=ORANGE, edgecolors="white", linewidths=1.0, zorder=3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -1.9)
    ax.set_xlim(0.2, 0.9)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Test PR-AUC (mean over 5 seeds)")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markeredgecolor="white", markersize=5)
               for c in (BLUE, ORANGE)]
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    fig.legend(handles, ["against my ratings (main)", "against the persona labels"], loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.1, columnspacing=1.2)
    path = OUT / "results_v1_prauc.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


def feed_figure() -> Path:
    results = feed.window_results(feed.load_config(Path("config/feed.yml")))
    get = {(r["window"], r["slot"]): r for r in results}
    bars = [  # (x, window, slot, tick label, color)
        (0.0, "v1", "v1", "v1", BLUE), (1.0, "v1", "random", "random", GRAY),
        (2.6, "v2", "v1", "v1", BLUE), (3.6, "v2", "v2", "v2", ORANGE), (4.6, "v2", "random", "random", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.95))
    for x, w, s, _, color in bars:
        r = get[(w, s)]
        share = 100 * r["liked"] / r["shown"]
        ax.bar(x, share, width=0.62, color=color, zorder=2)
        ax.text(x, share + 1.5, f"{share:.0f}%", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks([b[0] for b in bars], [b[3] for b in bars])
    for x, text in ((0.5, "Round 1 (Dec 6–9)"), (3.6, "Round 2 (Dec 12)")):
        ax.text(x, -10, text, ha="center", va="top", fontsize=6.5, color=TEXT2, transform=ax.transData, clip_on=False)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.set_ylabel("Liked, share of items shown")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.24)
    path = OUT / "feed_versions.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


PRINT_LABEL_ENTITIES = 80  # the tab names entities in 30+ items (85 names); in print only those in 80+ (21)


def spread_labels(fig, ax, texts: list, margin: float = 1.5, rounds: int = 300) -> None:
    """Push overlapping labels apart vertically, with a margin of `margin` points around each
    (deterministic; as pnews.graph's network figure, plus the margin)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    m = margin * fig.dpi / 72
    to_data = ax.transData.inverted()

    def box(t):
        b = t.get_window_extent(renderer)
        return b.x0 - m, b.y0 - m / 2, b.x1 + m, b.y1 + m / 2

    for _ in range(rounds):
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = box(texts[i]), box(texts[j])
                if a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]:
                    continue
                overlap = min(a[3], b[3]) - max(a[1], b[1])
                lower, upper = (i, j) if a[1] + a[3] <= b[1] + b[3] else (j, i)
                for k, sign in ((lower, -1), (upper, 1)):
                    px, py = ax.transData.transform(texts[k].get_position())
                    texts[k].set_position(to_data.transform((px, py + sign * (overlap / 2 + 0.5))))
                moved = True
        if not moved:
            break


def feed_graph_figure() -> Path | None:
    """The feed app's Graph tab in its default view, drawn for print: the saved layout
    (data/feed/graph.json), the tab's filters, colours, node sizes and labelling rule. y is flipped
    (the browser's y axis points down); labels get a white halo and are pushed apart."""
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    from pnews import feed_graph

    cfg = feed.load_config(Path("config/feed.yml"))
    view = feed_graph.load_view(cfg)
    if view is None:
        print("skipped feed_graph: no saved layout (data/feed/graph.json)")
        return None
    gcfg = cfg["graph"]
    ratings = {iid: r["rating"] for iid, r in feed.reader_ratings(cfg).items()}
    kept, edges = feed_graph.select(view, ratings, min_entity_items=gcfg["min_entity_items"],
                                    types=set(feed_graph.TYPES), similar=False)
    rows = view["nodes"]
    xy = {k: (rows[k]["x"], -rows[k]["y"]) for k in kept}
    k_pt = 0.2  # the tab's node radius (canvas units) to points

    fig, ax = plt.subplots(figsize=(7.0, 6.6))
    ax.add_collection(LineCollection([(xy[a], xy[b]) for a, b, _ in edges], linewidths=0.18,
                                     colors=[feed_graph.EDGE_COLORS[rel] for *_, rel in edges],
                                     zorder=1, rasterized=True))

    def color_of(r: dict) -> str:
        if r["type"] == "item":
            return feed_graph.ITEM_COLORS[feed_graph.item_status(r, ratings)]
        return feed_graph.NODE_COLORS[r["type"]]

    def size_of(r: dict) -> float:
        status = feed_graph.item_status(r, ratings) if r["type"] == "item" else ""
        return (2 * k_pt * feed_graph._size(r, status)) ** 2

    def layer(r: dict) -> int:  # entities, unrated items, rated items, topics, sources on top
        if r["type"] == "item":
            return 1 if feed_graph.item_status(r, ratings) in ("new", "v1") else 2
        return {"entity": 0, "topic": 3, "source": 4}[r["type"]]

    for z in range(5):
        ks = [k for k in kept if layer(rows[k]) == z]
        ax.scatter([xy[k][0] for k in ks], [xy[k][1] for k in ks], s=[size_of(rows[k]) for k in ks],
                   c=[color_of(rows[k]) for k in ks], linewidths=0, zorder=2 + z)

    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    texts = []
    for k in kept:
        r = rows[k]
        if r["type"] == "item" or (r["type"] == "entity" and r["degree"] < PRINT_LABEL_ENTITIES):
            continue
        font = {"source": (5.6, "#1f1f1e"), "topic": (5.0, "#5b3a99"), "entity": (4.2, "#6b6a64")}[r["type"]]
        x, y = xy[k]
        texts.append(ax.text(x, y - 0.012, r["label"], fontsize=font[0], color=font[1], ha="center", va="top",
                             path_effects=halo, zorder=8))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    fig.tight_layout(pad=0.2)
    spread_labels(fig, ax, texts)

    names = {"more_like_this": "My rating: more like this", "neutral": "My rating: neutral",
             "show_less": "My rating: show less", "new": "New item, not rated", "v1": "v1 item, not rated by me"}
    handles = [Line2D([], [], ls="", marker="o", ms=4, mew=0, color=feed_graph.ITEM_COLORS[k], label=t)
               for k, t in names.items()]
    handles += [Line2D([], [], ls="", marker="o", ms=4, mew=0, color=feed_graph.NODE_COLORS[k], label=t)
                for k, t in (("source", "Source"), ("topic", "Topic"),
                             ("entity", f"Entity (in {gcfg['min_entity_items']}+ items)"))]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
              fontsize=6, handletextpad=0.3, columnspacing=1.2)
    path = OUT / "feed_graph.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")  # dpi of the rasterized edge layer; nodes and text stay vector
    fig.savefig(path.with_suffix(".png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    kinds = {}
    for k in kept:
        key = rows[k]["type"] if rows[k]["type"] != "item" else feed_graph.item_status(rows[k], ratings)
        kinds[key] = kinds.get(key, 0) + 1
    print(f"feed_graph: {len(kept):,} nodes, {len(edges):,} edges; {kinds}")
    return path


def main() -> None:
    os.chdir(ROOT)  # the feed config's paths are relative to the repo root
    style()
    for path in (results_figure(), feed_figure(), feed_graph_figure()):
        if path:
            print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
