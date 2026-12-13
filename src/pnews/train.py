"""Multi-seed runner: every model in config/models.yml, grid search on validation, test on request.

For each model, every grid point runs once per seed. A run trains on the train items' persona
labels and scores every item; its decision threshold is tuned on validation (F1, persona
labels). The grid point with the best mean validation PR-AUC over seeds is selected.

Without --test, nothing is scored on test (tuning runs). With --test (the final run), the
selected grid point of each model is scored on the test items, against the reader's ratings
(main result) and the persona labels (secondary), as mean ± std over seeds, next to a
reference row: the persona labels themselves scored against the reader.

Outputs:
    data/results/<version>/runs.jsonl          every run: model, params, seed, validation metrics, time
    data/results/<version>/predictions.jsonl   selected grid points: score and prediction per item
                                               (validation items; test items with --test)
    report/tables/<version>_validation.md      selected grid point and validation scores per model
    report/tables/<version>.md / .json         test results (--test only): one table against the reader,
                                               one against the persona labels, same metrics

Usage:
    uv run python -m pnews.train --check          # inputs only: counts, shapes, no training
    uv run python -m pnews.train                  # all models, validation only
    uv run python -m pnews.train --models gcn,mlp # a subset
    uv run python -m pnews.train --test           # final run: also score test (once)
    uv run python -m pnews.train --render         # rewrite the test table from saved results
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from pnews.evaluate import best_threshold, binary_metrics, mean_std
from pnews.models.baselines import BASELINES
from pnews.models.data import ModelData

METRICS = ("f1", "pr_auc", "precision", "recall", "accuracy", "kappa", "roc_auc")


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"version", "graph_config", "labels", "rating_config", "seeds", "models"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    names = [m["name"] for m in cfg["models"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate model names")
    for m in cfg["models"]:
        if m["kind"] not in BASELINES and m["kind"] not in ("mlp", "gcn", "transformer"):
            raise ValueError(f"{path}: unknown kind {m['kind']!r} for {m['name']}")
    return cfg


def expand_grid(grid: dict | None) -> list[dict]:
    """All combinations, in the order the keys and values are written."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def fit_predict(entry: dict, data: ModelData, params: dict, seed: int) -> tuple[np.ndarray, dict]:
    kind = entry["kind"]
    if kind in BASELINES:
        t0 = time.time()
        scores = BASELINES[kind](data, params, seed)
        return np.asarray(scores, dtype=float), {"seconds": round(time.time() - t0, 2)}
    from pnews.models import gnn
    return gnn.fit_predict(kind, data, params, seed)


def run_model(entry: dict, data: ModelData, cfg: dict) -> dict:
    """Grid search on validation. Keeps the scores of every run in memory (small) so the
    selected grid point can be scored on test without retraining."""
    val = data.masks["validation"]
    base = {**(cfg.get("neural", {}) if entry["kind"] in ("mlp", "gcn", "transformer") else {}), **entry.get("params", {})}
    points = []
    for grid_params in expand_grid(entry.get("grid")):
        params = {**base, **grid_params}
        runs = []
        for seed in cfg["seeds"]:
            scores, info = fit_predict(entry, data, params, seed)
            thr = best_threshold(data.y[val], scores[val])
            runs.append({"seed": seed, "scores": scores, "threshold": thr,
                         "validation": binary_metrics(data.y[val], scores[val], thr), **info})
        sel = mean_std([r["validation"][cfg.get("selection_metric", "pr_auc")] for r in runs])[0]
        points.append({"params": params, "grid_params": grid_params, "runs": runs, "selection_score": sel})
        print(f"  {entry['name']} {grid_params}: validation {cfg.get('selection_metric', 'pr_auc')} {sel:.3f}", flush=True)
    best = max(range(len(points)), key=lambda k: (points[k]["selection_score"], -k))  # ties: first in grid order
    return {"name": entry["name"], "kind": entry["kind"], "points": points, "best": best}


def test_scores(result: dict, data: ModelData) -> dict:
    """Test metrics of the selected grid point, per seed, against reader ratings and persona labels."""
    test = data.masks["test"]
    if (data.reader_y[test] < 0).any():
        raise ValueError(f"{int((data.reader_y[test] < 0).sum())} test items have no reader rating")
    per_seed = []
    for r in result["points"][result["best"]]["runs"]:
        s = r["scores"][test]
        per_seed.append({"seed": r["seed"],
                         "reader": binary_metrics(data.reader_y[test], s, r["threshold"]),
                         "persona": binary_metrics(data.y[test], s, r["threshold"])})
    return {"per_seed": per_seed, "summary": {
        who: {m: mean_std([p[who][m] for p in per_seed]) for m in METRICS} for who in ("reader", "persona")}}


def persona_reference(data: ModelData, positive: str) -> dict:
    """The persona labels as a predictor of the reader: hard label for F1 etc., P(positive) for PR-AUC."""
    test = data.masks["test"]
    pred = np.array([lab == positive for lab in data.persona_label])[test]
    return binary_metrics(data.reader_y[test], data.persona_prob[test], None, pred=pred)


# ---------------------------------------------------------------- outputs


def _fmt(ms: tuple[float, float]) -> str:
    m, s = ms
    return "—" if m != m else f"{m:.3f} ± {s:.3f}"


def validation_table(results: list[dict], cfg: dict, data: ModelData) -> str:
    metric = cfg.get("selection_metric", "pr_auc")
    lines = [f"# {cfg['version']}: validation (model selection)", "",
             f"Graph {data.info.get('graph_version')}: {data.n_items} items (train {int(data.masks['train'].sum())}, "
             f"validation {int(data.masks['validation'].sum())}, test {int(data.masks['test'].sum())}). Labels: persona, "
             f"positive = more_like_this ({data.y[data.masks['train']].mean():.1%} of train, "
             f"{data.y[data.masks['validation']].mean():.1%} of validation). Seeds: {len(cfg['seeds'])}. "
             f"Grid point chosen by mean validation {metric}; threshold per run tuned on validation for F1.", "",
             "| model | grid points | selected | validation PR-AUC | validation F1 | seconds per run |",
             "|---|---:|---|---:|---:|---:|"]
    for r in results:
        p = r["points"][r["best"]]
        sel = ", ".join(f"{k}={v}" for k, v in p["grid_params"].items()) or "—"
        lines.append(f"| {r['name']} | {len(r['points'])} | {sel} | "
                     f"{_fmt(mean_std([x['validation']['pr_auc'] for x in p['runs']]))} | "
                     f"{_fmt(mean_std([x['validation']['f1'] for x in p['runs']]))} | "
                     f"{np.mean([x['seconds'] for x in p['runs']]):.1f} |")
    return "\n".join(lines) + "\n"


TABLE_METRICS = (("f1", "F1"), ("pr_auc", "PR-AUC"), ("precision", "precision"), ("recall", "recall"), ("kappa", "κ"))


def test_table(summaries: dict, seconds: dict, ref: dict, cfg: dict, data: ModelData) -> str:
    """Two tables with the same metrics: against the reader's ratings (main), then against the
    persona labels (secondary). `summaries`: model name -> test summary ({"reader": ..., "persona": ...})."""
    test = data.masks["test"]
    head = "| model | " + " | ".join(name for _, name in TABLE_METRICS) + " | seconds per run |"
    rule = "|---|" + "---:|" * (len(TABLE_METRICS) + 1)

    def rows(who: str) -> list[str]:
        return [f"| {name} | " + " | ".join(_fmt(s[who][m]) for m, _ in TABLE_METRICS) + f" | {seconds[name]:.1f} |"
                for name, s in summaries.items()]

    lines = [f"# {cfg['version']}: test results", "",
             f"Test items: {int(test.sum())} ({data.info.get('excluded_items', 0)} items on the exclusion list left out of the graph). "
             f"Mean ± std over {len(cfg['seeds'])} seeds; selected grid point and threshold from validation only. "
             "The same predictions are scored twice: against the reader's ratings (main result) and against the persona "
             "labels the models were trained on (secondary).", "",
             f"## Against the reader's ratings ({int(data.reader_y[test].sum())} more_like_this)", "",
             head, rule,
             "| *persona labels (reference)* | " + " | ".join(f"{ref[m]:.3f}" for m, _ in TABLE_METRICS) + " | — |",
             *rows("reader"), "",
             f"## Against the persona labels ({int(data.y[test].sum())} more_like_this)", "",
             "How well each model imitates the labeller it was trained on. No reference row: the persona labels "
             "score 1 against themselves.", "",
             head, rule, *rows("persona")]
    return "\n".join(lines) + "\n"


def render_test_table(cfg: dict, data: ModelData, out_dir: Path, tables: Path) -> str:
    """Rewrite <version>.md from the saved test results (<version>.json and runs.jsonl): no training,
    no rescoring of the test split."""
    saved = json.loads((tables / f"{cfg['version']}.json").read_text(encoding="utf-8"))
    runs = [json.loads(l) for l in (out_dir / cfg["version"] / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    summaries = {name: m["test"] for name, m in saved["models"].items()}
    seconds = {name: float(np.mean([r["seconds"] for r in runs if r["model"] == name and r["selected"]])) for name in summaries}
    table = test_table(summaries, seconds, saved["persona_reference"], cfg, data)
    (tables / f"{cfg['version']}.md").write_text(table, encoding="utf-8")
    return table


def _test_inputs(results: list[dict], tests: dict) -> tuple[dict, dict]:
    summaries = {r["name"]: tests[r["name"]]["summary"] for r in results}
    seconds = {r["name"]: float(np.mean([x["seconds"] for x in r["points"][r["best"]]["runs"]])) for r in results}
    return summaries, seconds


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_outputs(results: list[dict], data: ModelData, cfg: dict, out_dir: Path, tables: Path,
                  tests: dict | None = None, ref: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    meta = {"version": cfg["version"], "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "git_commit": _git_commit(), "graph_version": data.info.get("graph_version"), "seeds": cfg["seeds"],
            "test_scored": tests is not None}
    with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            for k, p in enumerate(r["points"]):
                for run in p["runs"]:
                    fh.write(json.dumps({"model": r["name"], "kind": r["kind"], "params": p["params"], "selected": k == r["best"],
                                         **{x: run[x] for x in run if x != "scores"}}) + "\n")
    keep = data.masks["validation"] | (data.masks["test"] if tests is not None else False)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            for run in r["points"][r["best"]]["runs"]:
                for k in np.flatnonzero(keep):
                    split = "test" if data.masks["test"][k] else "validation"
                    fh.write(json.dumps({"model": r["name"], "seed": run["seed"], "item_id": data.item_ids[k], "split": split,
                                         "score": round(float(run["scores"][k]), 6),
                                         "pred": int(run["scores"][k] >= run["threshold"])}) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (tables / f"{cfg['version']}_validation.md").write_text(validation_table(results, cfg, data), encoding="utf-8")
    if tests is not None:
        (tables / f"{cfg['version']}.md").write_text(test_table(*_test_inputs(results, tests), ref, cfg, data), encoding="utf-8")
        summary = {"meta": meta, "persona_reference": ref, "models": {
            r["name"]: {"selected": r["points"][r["best"]]["grid_params"], "test": tests[r["name"]]["summary"]} for r in results}}
        (tables / f"{cfg['version']}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- run


def run(cfg: dict, data: ModelData, names: list[str] | None, test: bool, out_dir: Path, tables: Path) -> list[dict]:
    entries = [m for m in cfg["models"] if names is None or m["name"] in names]
    if names is not None and len(entries) != len(set(names)):
        unknown = set(names) - {m["name"] for m in entries}
        raise ValueError(f"unknown model names: {sorted(unknown)}")
    results = []
    for entry in entries:
        print(f"{entry['name']} ({entry['kind']}): {len(expand_grid(entry.get('grid')))} grid points × {len(cfg['seeds'])} seeds", flush=True)
        results.append(run_model(entry, data, cfg))
    tests = ref = None
    if test:
        tests = {r["name"]: test_scores(r, data) for r in results}
        ref = persona_reference(data, cfg.get("positive", "more_like_this"))
    write_outputs(results, data, cfg, out_dir / cfg["version"], tables, tests, ref)
    print(validation_table(results, cfg, data))
    if test:
        print(test_table(*_test_inputs(results, tests), ref, cfg, data))
    return results


def check(data: ModelData) -> str:
    """Inputs only: counts and shapes. Prints no test labels."""
    m = data.masks
    from pnews.models.data import to_torch_graph
    g = to_torch_graph(data.hetero)
    lines = [f"items {data.n_items}: " + ", ".join(f"{s} {int(m[s].sum())}" for s in m),
             f"persona more_like_this: train {data.y[m['train']].mean():.1%}, validation {data.y[m['validation']].mean():.1%}",
             f"test items with a reader rating: {int((data.reader_y[m['test']] >= 0).sum())} of {int(m['test'].sum())}",
             "features: " + ", ".join(f"{k} {v.shape}" for k, v in data.features.items()),
             f"similar edges (both directions): {data.similar_edge_index.shape[1]}",
             f"graph for GCN/Transformer: {g['num_nodes']} nodes, {g['edge_index'].size(1)} edges, "
             f"{len(g['edge_type_names'])} edge types: {', '.join(g['edge_type_names'])}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/models.yml"))
    ap.add_argument("--models", help="comma-separated model names from the config (default: all)")
    ap.add_argument("--test", action="store_true", help="final run: also score the test items")
    ap.add_argument("--force", action="store_true", help="with --test: overwrite existing test results")
    ap.add_argument("--check", action="store_true", help="load inputs and print counts only; no training")
    ap.add_argument("--render", action="store_true",
                    help="rewrite the test table from the saved test results; no training, test not rescored")
    ap.add_argument("--out-dir", type=Path, default=Path("data/results"))
    ap.add_argument("--tables", type=Path, default=Path("report/tables"))
    args = ap.parse_args(argv)

    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = load_config(args.config)
    from pnews.models import data as model_data
    data = model_data.load(cfg)
    if args.check:
        print(check(data))
        return 0
    if args.render:
        print(render_test_table(cfg, data, args.out_dir, args.tables))
        return 0
    if args.test and (args.tables / f"{cfg['version']}.md").exists() and not args.force:
        print(f"test results for {cfg['version']} already exist; the test split is scored once per final run. "
              f"Use a new version in {args.config} or --force.", file=sys.stderr)
        return 1
    names = [n.strip() for n in args.models.split(",")] if args.models else None
    run(cfg, data, names, args.test, args.out_dir, args.tables)
    return 0


if __name__ == "__main__":
    sys.exit(main())
