"""Connected vs. isolated test items (midterm feedback: explain the sparsity implications).

Reads the saved test predictions of a final run (`pnews.train --test`); trains nothing and
scores nothing new. Only 1 of the 14 test items that share no entity with another item is a
reader positive, so per-group F1 or PR-AUC would mean nothing. The table asks a question that
needs no labels instead: how far do the graph models' predictions move away from the MLP's
(the same network without message passing) on isolated items, compared with connected ones?
If the graph has little to pass to an item, its prediction should stay close to the MLP's.

Groups (test items only):
    entities   items that share no entity with another item, vs. the rest
    similar    items with no `similar` edge, vs. the rest
Every item still has its source and 1-3 topics, so no item is cut off from the graph.

Per graph model, group and reference (MLP), all from the selected grid point of each model:
    score shift   mean |score - MLP score|, scores averaged over seeds first
    rank shift    mean |percentile rank - MLP percentile rank| among all test items (scale-free)
    flips         share of items whose decision differs from the MLP's, seeds paired, mean over seeds
    accuracy      against the reader, mean over seeds (footnote: groups this small, mostly negatives)

Output: report/tables/<version>_sparsity.md / .json

Usage:
    uv run python -m pnews.sparsity
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from pnews.models.data import ModelData

GROUPS = {"entities": "share no entity with another item", "similar": "have no `similar` edge"}


def isolated_masks(data: ModelData) -> dict[str, np.ndarray]:
    """Per group, a bool over items: True = isolated (no other item via that relation)."""
    ei = data.hetero["item", "mentions", "entity"].edge_index.numpy()
    deg = Counter(ei[1].tolist())
    ent_linked = {int(i) for i, e in zip(ei[0], ei[1]) if deg[int(e)] > 1}
    sim_linked = set(data.similar_edge_index.ravel().tolist())
    return {"entities": np.array([k not in ent_linked for k in range(data.n_items)]),
            "similar": np.array([k not in sim_linked for k in range(data.n_items)])}


def load_predictions(path: Path, item_index: dict[str, int], n: int) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Test predictions per model and seed: (score, pred) arrays over all items (NaN / -1 elsewhere)."""
    out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] != "test":
                continue
            runs = out[r["model"]]
            if r["seed"] not in runs:
                runs[r["seed"]] = (np.full(n, np.nan), np.full(n, -1))
            k = item_index[r["item_id"]]
            runs[r["seed"]][0][k], runs[r["seed"]][1][k] = r["score"], r["pred"]
    return dict(out)


def _seed_mean(runs: dict[int, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    return np.mean([s for s, _ in runs.values()], axis=0)


def graph_effect(model: dict, reference: dict, test: np.ndarray, group: np.ndarray) -> dict:
    """Shift of `model` away from `reference` on the items in `group` (a subset of `test`)."""
    seeds = sorted(set(model) & set(reference))
    if not seeds:
        raise ValueError("model and reference share no seed")
    m, r = _seed_mean(model), _seed_mean(reference)
    pct = lambda s: (rankdata(s[test]) - 1) / max(int(test.sum()) - 1, 1)  # noqa: E731
    rank_m, rank_r = np.full(len(m), np.nan), np.full(len(m), np.nan)
    rank_m[test], rank_r[test] = pct(m), pct(r)
    flips = [float(np.mean(model[s][1][group] != reference[s][1][group])) for s in seeds]
    return {"score_shift": float(np.mean(np.abs(m[group] - r[group]))),
            "rank_shift": float(np.mean(np.abs(rank_m[group] - rank_r[group]))),
            "flips": float(np.mean(flips)), "seeds": len(seeds)}


def accuracy(runs: dict, y: np.ndarray, group: np.ndarray) -> float:
    return float(np.mean([np.mean(p[group] == y[group]) for _, p in runs.values()]))


def build(data: ModelData, preds: dict, models: list[str], reference: str) -> dict:
    test = data.masks["test"]
    missing = [m for m in [*models, reference] if m not in preds]
    if missing:
        raise ValueError(f"no test predictions for {missing}; run `pnews.train --test` first")
    iso = isolated_masks(data)
    res = {"reference": reference, "models": models, "groups": {}}
    for g, mask in iso.items():
        for part, sel in (("isolated", mask & test), ("connected", ~mask & test)):
            row = {"n": int(sel.sum()), "reader_positives": int(data.reader_y[sel].sum()),
                   "persona_positives": int(data.y[sel].sum()),
                   "shift": {m: graph_effect(preds[m], preds[reference], test, sel) for m in models},
                   "accuracy": {m: accuracy(preds[m], data.reader_y, sel) for m in [reference, *models]}}
            res["groups"][f"{g}:{part}"] = row
    return res


def markdown(res: dict, version: str) -> str:
    ref, models = res["reference"], res["models"]
    lines = [f"# {version}: connected vs. isolated test items",
             "",
             f"Read from the saved test predictions (selected grid point, 5 seeds); nothing retrained. "
             f"Shift = how far each graph model's prediction moves from the {ref.upper()} (same network, no message passing): "
             "mean |score difference| (scores averaged over seeds), mean |percentile-rank difference| among all test items, "
             "and the share of decisions that differ (seeds paired). Every item keeps its source and topics, "
             "so isolated items still get messages through those.",
             "",
             "| group | items | reader + | persona + | " + " | ".join(
                 f"{m} score shift | {m} rank shift | {m} flips" for m in models) + " |",
             "|---|---:|---:|---:|" + "---:|" * (3 * len(models))]
    for key, row in res["groups"].items():
        g, part = key.split(":")
        label = f"{part}: {GROUPS[g]}" if part == "isolated" else f"{part} ({g})"
        cells = [f"{row['shift'][m]['score_shift']:.3f} | {row['shift'][m]['rank_shift']:.3f} | {row['shift'][m]['flips']:.1%}"
                 for m in models]
        lines.append(f"| {label} | {row['n']} | {row['reader_positives']} | {row['persona_positives']} | " + " | ".join(cells) + " |")
    lines += ["", "Accuracy against the reader (mean over seeds). Footnote only: the isolated groups are 14 items "
              "with 1–2 reader positives, so an all-negative predictor already scores 86–93%.", "",
              "| group | " + " | ".join([ref, *models]) + " |", "|---|" + "---:|" * (1 + len(models))]
    for key, row in res["groups"].items():
        lines.append(f"| {key.replace(':', ' ')} | " + " | ".join(f"{row['accuracy'][m]:.1%}" for m in [ref, *models]) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/models.yml"))
    ap.add_argument("--models", default="gcn,transformer", help="graph models to compare (comma-separated)")
    ap.add_argument("--reference", default="mlp", help="the same network without message passing")
    ap.add_argument("--results", type=Path, default=Path("data/results"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    args = ap.parse_args(argv)

    from pnews.models import data as model_data
    from pnews.train import load_config

    cfg = load_config(args.config)
    run_dir = args.results / cfg["version"]
    meta = json.loads((run_dir / "meta.json").read_text())
    if not meta.get("test_scored"):
        print(f"{run_dir}: test not scored; run `pnews.train --test` first", file=sys.stderr)
        return 1
    data = model_data.load(cfg)
    preds = load_predictions(run_dir / "predictions.jsonl", {i: k for k, i in enumerate(data.item_ids)}, data.n_items)
    res = build(data, preds, args.models.split(","), args.reference)
    res["meta"] = {"version": cfg["version"], "run_git_commit": meta.get("git_commit")}
    args.tables.mkdir(parents=True, exist_ok=True)
    md = markdown(res, cfg["version"])
    (args.tables / f"{cfg['version']}_sparsity.md").write_text(md, encoding="utf-8")
    (args.tables / f"{cfg['version']}_sparsity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
