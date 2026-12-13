"""Attention-based explanations from TransformerConv (course: interpretability of the
Transformer-based model, e.g. attention weights).

The final run keeps predictions, not trained weights, so the selected TransformerConv setting
(from `data/results/<version>/runs.jsonl`) is re-fitted once per seed. Training is
deterministic on the CPU, so the re-fitted scores must match the saved predictions; the run
stops if they don't. Nothing is scored on test again: item choice uses the saved run's
threshold and the reader ratings already scored in the final run.

What is read: each TransformerConv layer gives, for every item, a softmax over its incoming
neighbours (its source, entities, topics and `similar` items) per attention head. Weights here
are the mean over heads. The per-item tables use the last layer (the one that feeds the output);
the summary gives both layers.

Outputs:
    report/tables/<version>_attention.md / .json
        1. attention share per neighbour type over all test items (mean ± std over seeds), next
           to the share those neighbours have among the item's edges (what uniform attention gives)
        2. a few test items, chosen by fixed rules (below), with their most-attended neighbours

Item choice (from the first seed's re-fitted scores, decided before looking at attention):
    2 hits         reader more_like_this, predicted positive, highest scores
    1 miss         reader more_like_this, predicted negative, lowest score
    1 false alarm  reader not more_like_this, predicted positive, highest score
    1 isolated     shares no entity with another item, highest score

Usage:
    uv run python -m pnews.explain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from pnews.models.data import ModelData

MODEL = "transformer"
NEIGHBOUR = {"source-rev_from-item": "source", "entity-rev_mentions-item": "entity",
             "topic-rev_about-item": "topic", "item-similar-item": "similar item"}
TOLERANCE = 1e-5  # saved scores are rounded to 6 decimals


def selected_params(runs_path: Path, model: str = MODEL) -> tuple[dict, dict[int, float]]:
    """Params of the selected grid point and the decision threshold per seed."""
    params, thresholds = None, {}
    with runs_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["model"] == model and r["selected"]:
                params = r["params"]
                thresholds[r["seed"]] = r["threshold"]
    if params is None:
        raise ValueError(f"no selected {model} run in {runs_path}")
    return params, thresholds


def saved_scores(pred_path: Path, item_index: dict[str, int], n: int, model: str = MODEL) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    with pred_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["model"] == model:
                out.setdefault(r["seed"], np.full(n, np.nan))[item_index[r["item_id"]]] = r["score"]
    return out


def node_names(g: dict, nodes: dict) -> list[tuple[str, str]]:
    """(type, readable name) per global node index, in to_torch_graph's order."""
    out = []
    for t in g["order"]:
        for n in nodes[t]:
            out.append((t, n.get("title") or n.get("name") or n["id"]))
    return out


def item_attention(attention: list, g: dict) -> list[dict]:
    """Per layer: for edges into items, (target item, source node, edge type, weight = mean over heads)."""
    out = []
    for ei, alpha in attention:
        ei, w = ei.detach(), alpha.detach().mean(dim=1)
        into_items = ei[1] < g["n_items"]
        out.append({"src": ei[0][into_items].numpy(), "dst": ei[1][into_items].numpy(),
                    "type": g["edge_type"][into_items].numpy(), "w": w[into_items].numpy()})
    return out


def type_shares(layer: dict, items: np.ndarray, type_names: list[str]) -> tuple[dict, dict]:
    """Mean over `items` of (attention share, edge share) per neighbour type."""
    keep = np.isin(layer["dst"], items)
    dst, typ, w = layer["dst"][keep], layer["type"][keep], layer["w"][keep]
    att = {k: [] for k in NEIGHBOUR.values()}
    cnt = {k: [] for k in NEIGHBOUR.values()}
    order = np.argsort(dst, kind="stable")
    dst, typ, w = dst[order], typ[order], w[order]
    bounds = np.flatnonzero(np.diff(dst)) + 1
    for d_typ, d_w in zip(np.split(typ, bounds), np.split(w, bounds)):
        total = d_w.sum()
        for tid, name in enumerate(type_names):
            if name in NEIGHBOUR:
                sel = d_typ == tid
                att[NEIGHBOUR[name]].append(float(d_w[sel].sum() / total) if total > 0 else 0.0)
                cnt[NEIGHBOUR[name]].append(float(sel.mean()))
    mean = lambda v: float(np.mean(v)) if v else 0.0  # noqa: E731  (a type with no edges in this graph: share 0)
    return {k: mean(v) for k, v in att.items()}, {k: mean(v) for k, v in cnt.items()}


def choose_items(scores: np.ndarray, threshold: float, reader_y: np.ndarray, test: np.ndarray,
                 isolated: np.ndarray) -> list[tuple[str, int]]:
    pred = scores >= threshold
    picks: list[tuple[str, int]] = []

    def take(label: str, mask: np.ndarray, k: int, highest: bool = True):
        idx = np.flatnonzero(mask & test & ~np.isin(np.arange(len(scores)), [p for _, p in picks]))
        idx = idx[np.argsort(-scores[idx] if highest else scores[idx], kind="stable")][:k]
        picks.extend((label, int(i)) for i in idx)

    take("hit", (reader_y == 1) & pred, 2)
    take("miss", (reader_y == 1) & ~pred, 1, highest=False)
    take("false alarm", (reader_y == 0) & pred, 1)
    take("isolated", isolated, 1)
    return picks


def explain_item(k: int, layer: dict, names: list[tuple[str, str]], type_names: list[str], top: int) -> list[dict]:
    sel = layer["dst"] == k
    src, typ, w = layer["src"][sel], layer["type"][sel], layer["w"][sel]
    order = np.argsort(-w, kind="stable")[:top]
    return [{"type": NEIGHBOUR.get(type_names[typ[j]], type_names[typ[j]]), "name": names[src[j]][1],
             "weight": float(w[j]), "uniform": 1.0 / len(w)} for j in order]


def run(data: ModelData, params: dict, thresholds: dict[int, float], saved: dict[int, np.ndarray],
        seeds: list[int], top: int = 6) -> dict:
    from pnews.models import gnn
    from pnews.sparsity import isolated_masks

    test = data.masks["test"]
    test_idx = np.flatnonzero(test)
    nodes = data.info["nodes"]
    layers_by_seed, first = [], None
    for seed in seeds:
        scores, info, model, g = gnn.fit_predict(MODEL, data, params, seed, return_model=True)
        ref = saved.get(seed)
        if ref is None:
            raise ValueError(f"no saved {MODEL} predictions for seed {seed}")
        known = ~np.isnan(ref)
        diff = float(np.max(np.abs(scores[known] - ref[known])))
        if diff > TOLERANCE:
            raise ValueError(f"seed {seed}: re-fitted scores differ from the saved predictions by up to {diff:.2e}")
        with torch.no_grad():
            _, attention = model(g, return_attention=True)
        layers = item_attention(attention, g)
        layers_by_seed.append({"seed": seed, "max_score_diff": diff, "best_epoch": info["best_epoch"], "layers": layers})
        if first is None:
            first = (seed, scores, g)

    type_names = first[2]["edge_type_names"]
    summary = []
    for li in range(len(layers_by_seed[0]["layers"])):
        per_seed = [type_shares(s["layers"][li], test_idx, type_names) for s in layers_by_seed]
        summary.append({"layer": li + 1,
                        "attention": {k: (float(np.mean([a[k] for a, _ in per_seed])),
                                          float(np.std([a[k] for a, _ in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0)
                                      for k in NEIGHBOUR.values()},
                        "edge_share": per_seed[0][1]})

    seed, scores, g = first
    names = node_names(g, nodes)
    isolated = isolated_masks(data)["entities"]
    last = layers_by_seed[0]["layers"][-1]
    examples = []
    for label, k in choose_items(scores, thresholds[seed], data.reader_y, test, isolated):
        item = nodes["item"][k]
        shares, _ = type_shares(last, np.array([k]), type_names)
        examples.append({"case": label, "item_id": item["id"], "title": item["title"], "source": item["source_id"],
                         "score": float(scores[k]), "threshold": thresholds[seed],
                         "reader": int(data.reader_y[k]), "persona": int(data.y[k]),
                         "type_shares": shares, "top": explain_item(k, last, names, type_names, top)})
    return {"model": MODEL, "params": params, "seeds": seeds, "example_seed": seed,
            "checks": [{k: s[k] for k in ("seed", "max_score_diff", "best_epoch")} for s in layers_by_seed],
            "summary": summary, "examples": examples}


def markdown(res: dict, version: str) -> str:
    kinds = list(NEIGHBOUR.values())
    lines = [f"# {version}: TransformerConv attention", "",
             f"Selected setting re-fitted for seeds {', '.join(map(str, res['seeds']))}; re-fitted scores match the saved "
             f"predictions (largest difference {max(c['max_score_diff'] for c in res['checks']):.1e}). Weights are the mean over "
             "the 4 heads of each item's softmax over its incoming neighbours. Attention shows what the model weighted, "
             "not why the label is right; the model imitates the persona labels.", "",
             "## Attention share by neighbour type (test items)", "",
             "Mean over the 364 test items of the share of an item's attention that goes to each neighbour type "
             "(mean ± std over seeds), next to that type's share of the item's edges (what uniform attention would give).", "",
             "| layer | " + " | ".join(kinds) + " |", "|---|" + "---:|" * len(kinds)]
    for s in res["summary"]:
        lines.append(f"| layer {s['layer']} attention | " + " | ".join(f"{s['attention'][k][0]:.3f} ± {s['attention'][k][1]:.3f}" for k in kinds) + " |")
    lines.append("| share of edges | " + " | ".join(f"{res['summary'][0]['edge_share'][k]:.3f}" for k in kinds) + " |")
    lines += ["", f"## Example items (seed {res['example_seed']}, last layer)", "",
              "Chosen by fixed rules: the two highest-scored hits, the lowest-scored miss, the highest-scored false alarm, "
              "and the highest-scored item that shares no entity with another item. Reader / persona: 1 = more_like_this.", ""]
    for ex in res["examples"]:
        lines += [f"### {ex['case']}: {ex['title']} ({ex['source']})", "",
                  f"Score {ex['score']:.3f} (threshold {ex['threshold']:.3f}); reader {ex['reader']}, persona {ex['persona']}. "
                  "Attention by type: " + ", ".join(f"{k} {v:.2f}" for k, v in ex["type_shares"].items()) + ".", "",
                  "| neighbour | type | weight | uniform |", "|---|---|---:|---:|"]
        lines += [f"| {t['name']} | {t['type']} | {t['weight']:.3f} | {t['uniform']:.3f} |" for t in ex["top"]]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/models.yml"))
    ap.add_argument("--results", type=Path, default=Path("data/results"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    ap.add_argument("--top", type=int, default=6, help="neighbours shown per example item")
    args = ap.parse_args(argv)

    torch.use_deterministic_algorithms(True, warn_only=True)
    from pnews.models import data as model_data
    from pnews.train import load_config

    cfg = load_config(args.config)
    run_dir = args.results / cfg["version"]
    meta = json.loads((run_dir / "meta.json").read_text())
    if not meta.get("test_scored"):
        print(f"{run_dir}: test not scored; run `pnews.train --test` first", file=sys.stderr)
        return 1
    data = model_data.load(cfg)
    params, thresholds = selected_params(run_dir / "runs.jsonl")
    saved = saved_scores(run_dir / "predictions.jsonl", {i: k for k, i in enumerate(data.item_ids)}, data.n_items)
    res = run(data, params, thresholds, saved, list(cfg["seeds"]), args.top)
    res["meta"] = {"version": cfg["version"], "run_git_commit": meta.get("git_commit")}
    args.tables.mkdir(parents=True, exist_ok=True)
    md = markdown(res, cfg["version"])
    (args.tables / f"{cfg['version']}_attention.md").write_text(md, encoding="utf-8")
    (args.tables / f"{cfg['version']}_attention.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
