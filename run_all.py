"""personal-news (EM 626 course project): the end-to-end run and a read-only dashboard, in one file.

From the repo root, after `uv sync`:

    uv run python run_all.py               the dashboard in the browser: every result, as shipped
    uv run python run_all.py --pipeline    rerun v1 end to end in this terminal (no dashboard)
    uv run python run_all.py --pipeline --all-models   the same with all 11 models
    uv run streamlit run run_all.py        the dashboard, as the first command starts it

The rerun (here with --pipeline, or from the dashboard's Pipeline page) rebuilds v1 from the shipped
inputs: collected items, article text, the LLM and decision-model caches, the reader's ratings and
the hand-filled audit files. It runs every stage of src/pnews/ in order, writes into data/rerun/
(never over the shipped results) and ends by comparing each output with the shipped one.

- No API calls: the LLM stages run with --limit 0 (answers from the caches only) and without the
  API key; an item with no cached answer stops the run.
- Strictly v1: only items collected up to `freeze_at` (config/split.yml). Items collected later for
  the feed app change nothing; the entity review (last stages) is the one part on all items.
- Not rerun: collecting the feeds and fetching the article text (the feeds and pages have changed
  since), and the feed app's versions (experimental extension; its tables and feed are shown as
  shipped).
- Training: by default the quick run, MLP, GCN and TransformerConv (every grid point and seed;
  the models the later stages need), about 8 minutes in all; --all-models trains all 11 (about
  25 minutes, most of it gradient boosting). The comparison then covers the models trained.
- Embeddings: reused from the shipped data/embeddings/ (rows whose text is unchanged); --embed
  recomputes them (downloads nomic-ai/modernbert-embed-base, about 600 MB).

The dashboard writes nothing: the feed app runs read-only (no rating, Fetch or Train), and the
Pipeline page only starts the rerun above.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
RERUN = Path("data/rerun")             # relative to REPO: every stage runs with the repo root as cwd
STATUS = RERUN / "status.json"
LOG = RERUN / "pipeline.log"
KEEP = {STATUS.name, LOG.name}         # the rest of data/rerun/ is cleared at the start of a run
ITEMS_V1 = RERUN / "items_v1.jsonl"
CFG = RERUN / "config"
TABLES = RERUN / "report" / "tables"
NO_ENV = RERUN / "no.env"              # never created: the LLM stages find no API key
AUDIT_INPUTS = ["sample.json", "entity_worksheet.csv", "missed_entities.csv", "entity_review.csv"]  # hand-filled
FEED_ONLY = "PNEWS_READ_ONLY"          # read by app/feed.py
QUICK_MODELS = ["mlp", "gcn", "transformer"]  # the quick run: the models sparsity and explain need


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def dump_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


# =============================================================================== pipeline stages
# Each stage calls a module's main() with paths into data/rerun/; inputs not listed keep their usual paths.


def stage_prepare(opts) -> int:
    """v1's items and the rerun's copies of the configs that name intermediate files."""
    from pnews.split import _ts

    need = {"data/items.jsonl": "collected items", "data/content.jsonl": "article text",
            "data/enrichment/cache.jsonl": "LLM cache (entities)", "data/topics/cache.jsonl": "decision-model cache (topics)",
            "data/labels/cache.jsonl": "decision-model cache (persona labels)", "data/ratings/ratings.jsonl": "reader ratings",
            **{f"data/audit/{f}": "hand-filled audit file" for f in AUDIT_INPUTS}}
    missing = [f"{p} ({what})" for p, what in need.items() if not Path(p).exists()]
    if missing:
        raise SystemExit("missing input(s): " + "; ".join(missing) + ". data/content.jsonl is not in the public repo "
                         "(publishers' full text); it comes with the submission's data files.")
    freeze = load_yaml(Path("config/split.yml"))["freeze_at"]
    items = read_jsonl(Path("data/items.jsonl"))
    v1 = [i for i in items if _ts(i["first_seen_at"]) <= _ts(freeze)]
    write_jsonl(ITEMS_V1, v1)
    print(f"{len(items)} items collected; {len(v1)} up to freeze_at {freeze} (v1) -> {ITEMS_V1}; "
          f"{len(items) - len(v1)} later items (feed app) left out")

    g = load_yaml(Path("config/graph.yml"))
    g.update(split_file=str(RERUN / "splits" / "split_v1.jsonl"), topics_file=str(RERUN / "topics" / "topics.jsonl"),
             embed_dir=str(RERUN / "embeddings"), items_file=str(ITEMS_V1),
             entities_file=str(RERUN / "enrichment" / "entities.jsonl"))
    dump_yaml(CFG / "graph.yml", g)
    r = load_yaml(Path("config/rating.yml"))
    r["split_file"] = g["split_file"]
    dump_yaml(CFG / "rating.yml", r)
    m = load_yaml(Path("config/models.yml"))
    m.update(graph_config=str(CFG / "graph.yml"), labels=str(RERUN / "labels" / "persona_labels.jsonl"),
             rating_config=str(CFG / "rating.yml"))
    dump_yaml(CFG / "models.yml", m)
    (RERUN / "audit").mkdir(parents=True, exist_ok=True)
    for f in AUDIT_INPUTS:
        shutil.copy2(Path("data/audit") / f, RERUN / "audit" / f)
    print(f"configs with the rerun's paths in {CFG}/; hand-filled audit files copied to {RERUN / 'audit'}/")
    return 0


def check_cached(name: str, shipped: str, rerun: Path) -> int:
    """Stop if an item that has a shipped output got none here (no cached answer: the rerun makes no API calls)."""
    v1 = {i["item_id"] for i in read_jsonl(ITEMS_V1)}
    want = {r["item_id"] for r in read_jsonl(Path(shipped)) if r["item_id"] in v1} if Path(shipped).exists() else set()
    lost = want - {r["item_id"] for r in read_jsonl(rerun)}
    if lost:
        print(f"{len(lost)} v1 items have no cached {name} answer (e.g. {sorted(lost)[:3]}); the rerun makes no API calls")
        return 1
    return 0


def stage_entities(opts) -> int:
    from pnews import enrich
    out = RERUN / "enrichment" / "entities.jsonl"
    code = enrich.main(["--items", str(ITEMS_V1), "--out", str(out), "--fixed-out", str(RERUN / "enrichment" / "entities_fixed.jsonl"),
                        "--limit", "0", "--env-file", str(NO_ENV)])
    return code or check_cached("entity", "data/enrichment/entities.jsonl", out)


def stage_topics(opts) -> int:
    from pnews import topics
    out = RERUN / "topics" / "topics.jsonl"
    code = topics.main(["--items", str(ITEMS_V1), "--out", str(out), "--limit", "0", "--env-file", str(NO_ENV)])
    return code or check_cached("topic", "data/topics/topics.jsonl", out)


def stage_labels(opts) -> int:
    from pnews import label
    out = RERUN / "labels" / "persona_labels.jsonl"
    code = label.main(["--items", str(ITEMS_V1), "--out", str(out), "--limit", "0", "--env-file", str(NO_ENV)])
    return code or check_cached("persona label", "data/labels/persona_labels.jsonl", out)


def stage_split(opts) -> int:
    from pnews import split
    return split.main(["--items", str(ITEMS_V1), "--labels", str(RERUN / "labels" / "persona_labels.jsonl"),
                       "--out-dir", str(RERUN / "splits"), "--tables", str(TABLES)])


def stage_embed(opts) -> int:
    from pnews import embed
    out = RERUN / "embeddings"
    shipped = sorted(Path("data/embeddings").glob("emb_v1*"))
    if not opts.embed and shipped:
        out.mkdir(parents=True, exist_ok=True)
        for f in shipped:
            shutil.copy2(f, out / f.name)
        print("reusing the shipped embeddings (data/embeddings/): rows whose text is unchanged are kept, "
              "any other is embedded again; --embed recomputes them all")
    elif not opts.embed:
        print("no shipped embeddings in data/embeddings/: computing them (downloads the model)")
    return embed.main(["--items", str(ITEMS_V1), "--out-dir", str(out)])


def stage_graph(opts) -> int:
    from pnews import graph
    return graph.main(["--config", str(CFG / "graph.yml"), "--out-dir", str(RERUN / "graphs"),
                       "--report-dir", str(RERUN / "report")])


def stage_train(opts) -> int:
    from pnews import train
    t0 = time.time()
    if opts.all_models:
        print("all 11 models (--all-models)")
    else:
        print(f"quick run: {', '.join(QUICK_MODELS)}, every grid point and seed (all 11 models: --all-models)")
    code = train.main(["--config", str(CFG / "models.yml"), "--test", "--out-dir", str(RERUN / "results"),
                       "--tables", str(TABLES), *([] if opts.all_models else ["--models", ",".join(QUICK_MODELS)])])
    print(f"training and test scoring took {(time.time() - t0) / 60:.1f} min")
    return code


def stage_sparsity(opts) -> int:
    from pnews import sparsity
    return sparsity.main(["--config", str(CFG / "models.yml"), "--results", str(RERUN / "results"), "--tables", str(TABLES)])


def stage_explain(opts) -> int:
    from pnews import explain
    return explain.main(["--config", str(CFG / "models.yml"), "--results", str(RERUN / "results"), "--tables", str(TABLES)])


def stage_agreement(opts) -> int:
    from pnews import agreement
    return agreement.main(["--rating-config", str(CFG / "rating.yml"), "--labels", str(RERUN / "labels" / "persona_labels.jsonl"),
                           "--out", str(TABLES / "persona_reader_agreement.md")])


def audit(command: str, *extra: str) -> int:
    from pnews import audit as audit_mod
    return audit_mod.main([command, "--out-dir", str(RERUN / "audit"), "--tables", str(TABLES), *extra])


def stage_spacy(opts) -> int:
    return audit("spacy", "--entities", str(RERUN / "enrichment" / "entities.jsonl"), "--items", str(ITEMS_V1))


def stage_expert(opts) -> int:
    return audit("score", "--entities", str(RERUN / "enrichment" / "entities.jsonl"), "--items", str(ITEMS_V1))


def stage_boilerplate(opts) -> int:
    return audit("boilerplate")  # all items (data/items.jsonl), from the LLM cache


def stage_fixes(opts) -> int:
    return audit("apply", "--fixes", str(CFG / "entity_fixes.yml"))  # all items; the review fixes into the rerun's config


def stage_compare(opts) -> int:
    results = compare_all(None if opts.all_models else set(QUICK_MODELS))
    (RERUN / "comparison.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    off = [r for r in results if r["result"] != "identical"]
    for r in off:  # only what is not identical; every output's detail and diff is in comparison.json
        print(f"{r['output']}: {r['result']} ({r['detail']})")
    print(f"{len(results) - len(off)} of {len(results)} outputs identical to the shipped ones (run times, dates and git "
          "commits ignored" + ("" if opts.all_models else f"; model results for the quick run's {', '.join(QUICK_MODELS)}")
          + f"); details and diffs in {RERUN / 'comparison.json'}")
    return 0


STAGES = [
    ("v1 items and the rerun's configs", stage_prepare),
    ("entities (LLM cache)", stage_entities),
    ("topics (decision-model cache)", stage_topics),
    ("persona labels (decision-model cache)", stage_labels),
    ("split", stage_split),
    ("embeddings", stage_embed),
    ("graph v1", stage_graph),
    ("training and test scoring", stage_train),
    ("connected vs. isolated test items", stage_sparsity),
    ("TransformerConv attention", stage_explain),
    ("persona-reader agreement", stage_agreement),
    ("entity validation: spaCy", stage_spacy),
    ("entity validation: expert check", stage_expert),
    ("entity review, all items: boilerplate rule", stage_boilerplate),
    ("entity review, all items: review fixes", stage_fixes),
    ("comparison with the shipped results", stage_compare),
]


# =============================================================================== comparison
# (output, shipped path, rerun path under data/rerun/, kind)
COMPARE = [
    ("entities (v1 items)", "data/enrichment/entities.jsonl", "enrichment/entities.jsonl", "rows"),
    ("topics (v1 items)", "data/topics/topics.jsonl", "topics/topics.jsonl", "rows"),
    ("persona labels", "data/labels/persona_labels.jsonl", "labels/persona_labels.jsonl", "rows"),
    ("split", "data/splits/split_v1.jsonl", "splits/split_v1.jsonl", "rows"),
    ("embeddings (v1 items)", "data/embeddings", "embeddings", "embeddings"),
    ("split table", "report/tables/split_v1_stats.md", "report/tables/split_v1_stats.md", "text"),
    ("graph statistics", "report/tables/graph_v1_stats.json", "report/tables/graph_v1_stats.json", "json"),
    ("validation results (model selection)", "report/tables/results_v1_validation.md", "report/tables/results_v1_validation.md", "text"),
    ("test predictions", "data/results/results_v1/predictions.jsonl", "results/results_v1/predictions.jsonl", "predictions"),
    ("test results", "report/tables/results_v1.json", "report/tables/results_v1.json", "json"),
    ("test results table", "report/tables/results_v1.md", "report/tables/results_v1.md", "text"),
    ("connected vs. isolated items", "report/tables/results_v1_sparsity.json", "report/tables/results_v1_sparsity.json", "json"),
    ("attention", "report/tables/results_v1_attention.json", "report/tables/results_v1_attention.json", "json"),
    ("persona-reader agreement", "report/tables/persona_reader_agreement.md", "report/tables/persona_reader_agreement.md", "text"),
    ("spaCy agreement", "report/tables/entity_spacy_agreement.md", "report/tables/entity_spacy_agreement.md", "text"),
    ("expert check", "report/tables/entity_validation.md", "report/tables/entity_validation.md", "text"),
    ("boilerplate rule (all items)", "report/tables/entity_boilerplate.md", "report/tables/entity_boilerplate.md", "text"),
    ("boilerplate lines (all items)", "data/audit/boilerplate_lines.csv", "audit/boilerplate_lines.csv", "text"),
    ("review fixes (all items)", "report/tables/entity_rules.md", "report/tables/entity_rules.md", "text"),
    ("review fixes file", "config/entity_fixes.yml", "config/entity_fixes.yml", "text"),
]
VOLATILE = {"seconds", "created_at", "updated_at", "git_commit", "run_git_commit"}  # differ on every run


def strip_volatile(x):
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [strip_volatile(v) for v in x]
    return x


def mask_md(text: str) -> str:
    """Blank the cells under a markdown table header that mentions seconds (run times)."""
    out, mask = [], None
    for line in text.splitlines():
        if line.startswith("|"):
            cells = line.split("|")
            if mask is None:
                mask = {j for j, c in enumerate(cells) if "seconds" in c.lower()}
            elif mask and not set(line) <= set("|-: "):
                cells = ["…" if j in mask else c for j, c in enumerate(cells)]
            line = "|".join(cells)
        else:
            mask = None
        out.append(line)
    return "\n".join(out)


def only_models(text: str, models: set[str] | None) -> str:
    """Drop table rows of models the rerun did not train (the quick run)."""
    if models is None:
        return text
    others = {m["name"] for m in load_yaml(Path("config/models.yml"))["models"]} - models
    return "\n".join(l for l in text.splitlines()
                     if not (l.startswith("|") and l.split("|")[1].strip().strip("*") in others))


def text_diff(a: str, b: str, name: str) -> str:
    lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), f"shipped/{name}", f"rerun/{name}", lineterm="", n=1))
    return "\n".join(lines[:300]) + ("\n… (diff cut at 300 lines)" if len(lines) > 300 else "")


def compare_one(output: str, shipped: Path, rerun: Path, kind: str, v1: set[str], models: set[str] | None = None) -> dict:
    """models: the models the rerun trained (None: all); results of other models are left out of the comparison."""
    res = {"output": output, "shipped": str(shipped), "rerun": str(rerun), "result": "identical", "detail": "", "diff": ""}
    if not shipped.exists():
        return {**res, "result": "not shipped", "detail": "no shipped file to compare with"}
    if not rerun.exists():
        return {**res, "result": "missing", "detail": "the rerun did not write it (an earlier stage failed?)"}
    if kind == "rows":
        a = {r["item_id"]: strip_volatile(r) for r in read_jsonl(shipped) if r["item_id"] in v1}
        b = {r["item_id"]: strip_volatile(r) for r in read_jsonl(rerun)}
        diff = sorted(i for i in a.keys() | b.keys() if a.get(i) != b.get(i))
        res["detail"] = f"{len(b)} rows"
        if diff:
            res.update(result="differs", detail=f"{len(diff)} of {len(a | b)} rows differ (e.g. {', '.join(diff[:3])})",
                       diff="\n\n".join(text_diff(json.dumps(a.get(i), indent=1, ensure_ascii=False),
                                                  json.dumps(b.get(i), indent=1, ensure_ascii=False), i) for i in diff[:5]))
        return res
    if kind == "embeddings":
        import numpy as np
        from pnews.embed import load_embeddings
        va, ia = load_embeddings(shipped, "emb_v1")
        vb, ib = load_embeddings(rerun, "emb_v1")
        ids = sorted(ib)
        if set(ids) - set(ia):
            return {**res, "result": "differs", "detail": f"{len(set(ids) - set(ia))} items not in the shipped embeddings"}
        a, b = va[[ia[i] for i in ids]], vb[[ib[i] for i in ids]]
        gap = float(np.abs(a - b).max()) if len(ids) else 0.0
        res["detail"] = f"{len(ids)} items x {b.shape[1]} dimensions"
        if gap:
            res.update(result="close" if gap < 1e-4 else "differs", detail=res["detail"] + f"; largest difference {gap:.1e}")
        return res
    if kind == "predictions":
        a = {(r["model"], r["seed"], r["item_id"]): r for r in read_jsonl(shipped) if models is None or r["model"] in models}
        b = {(r["model"], r["seed"], r["item_id"]): r for r in read_jsonl(rerun)}
        if a.keys() != b.keys():
            return {**res, "result": "differs", "detail": f"rows: shipped {len(a)}, rerun {len(b)}; not the same models/seeds/items"}
        gaps = {}
        for k in a:
            d = abs(float(a[k]["score"]) - float(b[k]["score"]))
            gaps[k[0]] = max(gaps.get(k[0], 0.0), d)
        flips = sum(a[k].get("pred") != b[k].get("pred") for k in a)
        res["detail"] = f"{len(a)} predictions ({len(gaps)} models x seeds x items)"
        if models is not None:
            res["detail"] = f"{len(a)} predictions ({', '.join(sorted(gaps))} x seeds x items)"
        if any(gaps.values()) or flips:
            worst = ", ".join(f"{m} {g:.1e}" for m, g in sorted(gaps.items(), key=lambda x: -x[1]) if g)[:300]
            res.update(result="close" if max(gaps.values()) < 1e-4 and not flips else "differs",
                       detail=res["detail"] + f"; largest score difference per model: {worst}; decisions changed: {flips}")
        return res
    if kind == "json":
        ja, jb = (strip_volatile(json.loads(p.read_text(encoding="utf-8"))) for p in (shipped, rerun))
        if models is not None and isinstance(ja.get("models"), dict):
            ja["models"] = {k: v for k, v in ja["models"].items() if k in models}
        a, b = (json.dumps(j, indent=1, ensure_ascii=False, sort_keys=True) for j in (ja, jb))
    else:
        a, b = (only_models(mask_md(p.read_text(encoding="utf-8")), models) for p in (shipped, rerun))
    if a != b:
        d = text_diff(a, b, shipped.name)
        changed = sum(1 for l in d.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
        res.update(result="differs", detail=f"{changed} changed lines", diff=d)
    return res


def compare_all(models: set[str] | None = None) -> list[dict]:
    v1 = {i["item_id"] for i in read_jsonl(ITEMS_V1)} if ITEMS_V1.exists() else set()
    return [compare_one(o, Path(s), RERUN / r, k, v1, models) for o, s, r, k in COMPARE]


# =============================================================================== running the pipeline


def write_status(status: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
    os.replace(tmp, STATUS)  # the dashboard never reads half a file


def clear_rerun() -> None:
    RERUN.mkdir(parents=True, exist_ok=True)
    for p in RERUN.iterdir():
        if p.name not in KEEP:
            shutil.rmtree(p) if p.is_dir() else p.unlink()


def run_pipeline(opts) -> int:
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)  # as pnews.train
    os.environ.pop("OPENROUTER_API_KEY", None)                 # no API calls, even with a key in the environment
    clear_rerun()
    status = {"pid": os.getpid(), "started_at": now(), "options": {"embed": opts.embed, "all_models": opts.all_models},
              "stages": [{"name": n, "state": "pending"} for n, _ in STAGES]}
    write_status(status)
    print(f"rerun of v1 into {RERUN}/ (shipped results untouched); started {status['started_at']}", flush=True)
    code, t_all = 0, time.time()
    try:
        for k, (name, fn) in enumerate(STAGES):
            stage = status["stages"][k]
            stage.update(state="running", started_at=now())
            write_status(status)
            print(f"\n== {k + 1}/{len(STAGES)} {name}", flush=True)
            t0 = time.time()
            try:
                rc = fn(opts)
            except SystemExit as exc:
                if exc.code not in (None, 0) and not isinstance(exc.code, int):
                    print(exc.code)
                rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            except Exception:  # noqa: BLE001 -- report it and stop; later stages need this one's output
                traceback.print_exc()
                rc = 1
            stage.update(state="failed" if rc else "done", seconds=round(time.time() - t0, 1))
            write_status(status)
            sys.stdout.flush()
            if rc:
                print(f"== {name} failed (exit {rc}); later stages skipped", flush=True)
                code = rc
                break
    except KeyboardInterrupt:
        print("\n== stopped", flush=True)
        code = 130
    status.update(finished_at=now(), exit_code=code, minutes=round((time.time() - t_all) / 60, 1))
    write_status(status)
    print(f"\n== {'finished' if code == 0 else 'ended'} in {status['minutes']} min (exit {code})", flush=True)
    return code


class Tee:
    """Terminal output also goes to the log, so the dashboard shows a run started here."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s: str) -> int:
        self.stream.write(s)
        self.log.write(s)
        return len(s)

    def flush(self) -> None:
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def alive(pid: int) -> bool:
    try:  # a run this server started and that has ended (e.g. stopped) is reaped here; else it stays a zombie
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass  # not this process's child (started from a terminal or by an earlier server)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pipeline_status() -> dict | None:
    if not STATUS.exists():
        return None
    s = json.loads(STATUS.read_text(encoding="utf-8"))
    s["state"] = "finished" if "finished_at" in s else ("running" if alive(s["pid"]) else "stopped")
    return s


def start_pipeline(embed: bool, all_models: bool) -> None:
    """Start the rerun in the background (one at a time); output to data/rerun/pipeline.log."""
    s = pipeline_status()
    if s and s["state"] == "running":
        return
    RERUN.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    with LOG.open("w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-u", str(REPO / "run_all.py"), "--pipeline", "--job",
                              *(["--embed"] if embed else []), *(["--all-models"] if all_models else [])],
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True, env=env)
    if not STATUS.exists() or json.loads(STATUS.read_text(encoding="utf-8")).get("pid") != p.pid:
        write_status({"pid": p.pid, "started_at": now(), "options": {"embed": embed, "all_models": all_models},
                      "stages": [{"name": n, "state": "pending"} for n, _ in STAGES]})


def stop_pipeline() -> None:
    s = pipeline_status()
    if s and s["state"] == "running":
        os.killpg(os.getpgid(s["pid"]), signal.SIGTERM)


# =============================================================================== tables
# Every table in the dashboard is a markdown table drawn by st.markdown, so they all look alike: the
# report files as written, with their columns aligned by content (numbers right, text left), and
# the tables built here (md_table).

_PIPE = re.compile(r"(?<!\\)\|")
_NUMBER = re.compile(r"[-+−]?(\d[\d,]*(\.\d+)?|\.\d+)(e[-+]?\d+)?%?")


def _cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
    return [c.strip() for c in _PIPE.split(s)]


def _is_row(line: str) -> bool:
    return line.lstrip().startswith("|")


def _is_rule(line: str) -> bool:
    return _is_row(line) and "-" in line and set(line.strip()) <= set("|-: ")


def number_like(cell: str) -> bool | None:
    """True for a number (12, 0.462 ± 0.010, 16%, 38 / 38, < 1e-300), False for text, None for an
    empty or dash cell, which fits either kind of column."""
    c = cell.strip().strip("*_").strip()
    if c in ("", "—", "–", "-", "…"):
        return None
    return all(_NUMBER.fullmatch(p) for p in re.split(r"\s*[±/]\s*", c.lstrip("<>≤≥ ")))


def align_tables(md: str) -> str:
    """The markdown with each table's columns aligned by content: numbers right, text left."""
    lines, out, i = md.splitlines(), [], 0
    while i < len(lines):
        if _is_row(lines[i]) and i + 1 < len(lines) and _is_rule(lines[i + 1]):
            j = i + 2
            while j < len(lines) and _is_row(lines[j]):
                j += 1
            body = [_cells(line) for line in lines[i + 2:j]]
            rule = []
            for k in range(len(_cells(lines[i]))):
                kinds = [number_like(r[k]) for r in body if k < len(r)]
                rule.append("---:" if any(kinds) and False not in kinds else "---")
            out += [lines[i], "|" + "|".join(rule) + "|", *lines[i + 2:j]]
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def md_table(headers: list[str], rows: list[list], right: tuple[int, ...] | None = None) -> str:
    """A markdown table. right: the indexes of right-aligned columns (default: aligned by content)."""
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(map(cell, headers)) + " |", "|" + "---|" * len(headers),
             *("| " + " | ".join(map(cell, r)) + " |" for r in rows)]
    if right is None:
        return align_tables("\n".join(lines))
    lines[1] = "|" + "|".join("---:" if k in right else "---" for k in range(len(headers))) + "|"
    return "\n".join(lines)


# =============================================================================== dashboard


def dashboard() -> None:
    import streamlit as st

    os.chdir(REPO)
    os.environ[FEED_ONLY] = "1"  # app/feed.py: no rating, Fetch or Train; nothing written
    st.set_page_config(page_title="personal-news: EM 626 project", layout="wide")

    @st.cache_data(show_spinner=False)
    def read_text(path: str, mtime: float) -> str:
        return Path(path).read_text(encoding="utf-8")

    def text(path: str | Path) -> str | None:
        p = Path(path)
        return read_text(str(p), p.stat().st_mtime) if p.exists() else None

    def table(path: str, note: str | None = None) -> None:
        """A report file (markdown) without its title, which the page gives."""
        md = text(path)
        if md is None:
            st.warning(f"`{path}` is missing.")
            return
        lines = md.splitlines()
        body = "\n".join(lines[1:] if lines and lines[0].startswith("# ") else lines)
        body = re.sub(r"^(#{2,4}) ", lambda m: "#" * (len(m[1]) + 2) + " ", body, flags=re.M)  # below the page's headings
        st.markdown(align_tables(body))
        st.caption(f"`{path}`" + (f" · {note}" if note else ""))

    @st.cache_data(show_spinner=False)
    def feed_duel(mtimes: tuple) -> dict | None:
        """The newest interleaved comparison in the feed app (v2 vs. v1), from its rating files."""
        try:
            from pnews import feed
            return (feed.interleaving(feed.window_results(feed.load_config(Path("config/feed.yml")))) or [None])[-1]
        except Exception:  # noqa: BLE001 -- the summary line is optional
            return None

    freeze = load_yaml(Path("config/split.yml"))["freeze_at"]
    labels_cfg = load_yaml(Path("config/decisions.yml"))["labels"]

    # ------------------------------------------------------------------ overview
    def overview() -> None:
        st.title("personal-news")
        st.markdown(
            "A personal news digest that learns which articles one reader wants: the EM 626 course project. "
            "Articles from 37 news and blog feeds become a graph of **articles, sources, entities and topics**, and "
            "graph neural networks are compared with simpler models at predicting what the reader wants to read.")
        from pnews.exclude import load_exclusions
        from pnews.split import _ts
        feeds = load_yaml(Path("config/feeds.yml"))["feeds"]
        items = read_jsonl(Path("data/items.jsonl"))
        v1 = sum(_ts(i["first_seen_at"]) <= _ts(freeze) for i in items)
        excluded = load_exclusions(Path("config/exclude.yml"))
        split = [r for r in read_jsonl(Path("data/splits/split_v1.jsonl")) if r["item_id"] not in excluded]
        c = st.columns(5)
        c[0].metric("Sources", len(feeds))
        c[1].metric("Items in v1", f"{v1:,}", help=f"collected up to {freeze[:10]} (freeze)")
        c[2].metric("Graph items", f"{len(split):,}", help="most recent 150 per source, minus the exclusion list")
        n = {s: sum(r["split"] == s for r in split) for s in ("train", "validation", "test")}
        c[3].metric("Test items", n["test"], help=f"rated by the reader; train {n['train']}, validation {n['validation']} "
                                                 "(persona labels)")
        c[4].metric("Items in the feed app", f"{len(items):,}", help="v1's items plus those collected later (experimental extension)")

        t = st.tabs(["Summary", "How it works", "Glossary"])
        with t[0]:
            files = [Path("data/feedback/feedback.jsonl"), Path("data/feedback/shown.jsonl")]
            duel = feed_duel(tuple(p.stat().st_mtime if p.exists() else 0 for p in files))
            v2 = (f"- In the feed app, **v2**, retrained with the reader's ratings added, did better than v1 on new articles: the "
                  f"reader liked {duel['liked'][0]} of the articles v2 placed against {duel['liked'][1]} of v1's (sign test "
                  f"p = {duel['sign_test_p']:.3f}" + (", not significant at the 5% level" if duel["sign_test_p"] >= 0.05 else "")
                  + "; one reader, so indicative).\n" if duel and duel["newest"] == "v2" else "")
            recipe = ""
            v1r, cand = text("report/tables/results_v1.json"), text("data/versions/v2/candidates.json")
            if v1r and cand:  # each version's models as trained and scored (the report's Table 6)
                a = max(r["test"]["reader"]["pr_auc"][0] for r in json.loads(v1r)["models"].values())
                b = max(c["pr_auc"][0] for c in json.loads(cand))
                recipe = (f"- Model by model, every v2 model scores higher against the reader than its v1 version: best "
                          f"PR-AUC {b:.3f} on v2's validation ratings against {a:.3f} on v1's test ratings (different sets, "
                          "and v2's scores are optimistic; Feed app page, *v1 vs. v2 models* tab).\n")
            st.markdown(f"""
**The question.** Can the links between articles (shared entities, shared topics, similar text) help predict which new
articles one reader will want? Graph neural networks (GCN and TransformerConv) learn from those links; the baselines
ignore them.

**How it was tested (v1).** Articles collected up to the freeze ({freeze[:10]}) were split by date within each source.
A decision model, given a written description of the reader (the *persona*), labelled the training and validation
articles, and every model learned from those labels. The reader rated the 364 test articles by hand, and each model was
scored once against those ratings.

**What came out.**
- Against the reader's ratings, the best model is a random forest on the text embedding, source and topics (PR-AUC 0.506;
  a random order scores about 0.27). GCN (0.485) does better than the same network without the graph (MLP, 0.434), but not
  better than the random forest; TransformerConv scores 0.419.
- The best model predicts the reader only about as well as the persona labels themselves (F1 0.490 ± 0.011 against
  0.488). The models learn to imitate the persona, and the persona agrees only moderately with the reader (Cohen's
  κ = 0.29).
- Against the persona labels, the graph helps: GCN has the best PR-AUC (0.822, against the MLP's 0.785).
- The extracted entities are accurate: 98% are real entities in an expert check, and the LLM finds 90% of them.
{v2}{recipe}
**v1 and v2.** *v1* is the course project: the frozen articles, graph v1 and the models trained on persona labels
(results_v1; the pages under **Results (v1)**). *v2* exists only in the feed app, the experimental extension: new
articles collected after the freeze were ranked by the models, the reader rated what they saw, and v2 was trained on
all the reader's ratings (those and v1's test ratings) plus the persona labels. So v2 is compared with v1 on new
articles in the feed, and its models are scored on its own validation ratings.

**Where to look.** Every page starts with a summary like this one.
- **Pipeline**: rerun v1 from the saved inputs, here in the browser (about 8 minutes).
- **Data and labels**: the sources, the split, and how the persona labels compare with the reader's ratings.
- **Graph**: what the graph looks like: counts, connectivity, statistical tests and two figures.
- **Model results**: the main result, every model against the reader's ratings and the persona labels.
- **Explanations**: what TransformerConv pays attention to, and whether the graph helps articles with few links.
- **Entity validation**: how accurate the LLM's entities are, and how they were cleaned up.
- **Feed app**: the experimental extension with v1 and v2, read-only, with v1's and v2's models side by side.
- **Configs**: every setting the pipeline reads.
""")
            st.caption("Everything shown is read from the repo's files (report/tables/, report/figures/, data/); the "
                       "dashboard writes nothing.")
        with t[1]:
            st.graphviz_chart(PIPELINE_DOT, width="stretch")
            st.caption("Blue: labels from a decision model (training and validation). Yellow: the reader's own ratings "
                       "(test only). Dashed: the experimental extension.")
            st.markdown("""
1. **Collect.** Read the 37 feeds and download each article's text. Done once, up to the freeze; the rerun starts after
   this step, because the feeds and pages have changed since.
2. **Describe.** An LLM lists each article's entities, a decision model picks its topics, and a text model computes its
   embedding. Code checks every answer (format, closed lists, entities must appear in the text), and answers are cached.
3. **Graph.** Keep the 150 newest articles per source, split them by date into train, validation and test, and link
   each to its source, entities, topics and most similar articles.
4. **Train.** 11 models learn from the persona labels, each with 5 random seeds; settings are chosen on validation.
5. **Test.** Each model is scored once on the test articles, against the reader's ratings (main) and the persona labels.
6. **Explain and check.** Where TransformerConv's attention goes, articles with few links, persona–reader agreement,
   and the entity checks.

The **Pipeline** page reruns steps 2–6 from the saved inputs, with no API calls. The **feed app** takes the models to new
articles: the reader's ratings there train v2.
""")
        with t[2]:
            st.markdown(md_table(["term", "meaning"], [
                ["article (item)", "One post from a feed: title, link, date and the page's main text. The tables call them items."],
                ["source", "One of the 37 RSS feeds."],
                ["entity", "A person, organization, product or place an article mentions, listed by an LLM and kept only "
                           "if it appears in the text."],
                ["topic", "One of 29 fixed topics; a decision model gives each article 1 to 3."],
                ["embedding", "768 numbers computed from an article's text by a text model (modernbert-embed-base); "
                              "articles with similar text get similar numbers."],
                ["graph", "Articles, sources, entities and topics as nodes; edges link each article to its source, "
                          "entities, topics and its 5 most similar articles."],
                ["persona", f"A written description of the reader's interests (`{labels_cfg['persona_file']}`)."],
                ["persona labels", "A decision model's answer for each article, given the persona: more like this, neutral "
                                   "or show less. The training and validation labels."],
                ["reader ratings", "The reader's own answers on the 364 test articles: the real test, never used for training in v1."],
                ["more like this", "The positive class. The models predict more like this against the rest (neutral or show less)."],
                ["decision model", "A model that returns a probability for each of a fixed set of answers instead of free text "
                                   "(OpenRouter's decisions API)."],
                ["train, validation, test", "Within each source, by date: the oldest 60% of articles to learn from, the next "
                                            "15% to choose settings, the newest 25% to score once."],
                ["seed", "The starting point of the random parts of training. Each model runs with 5 seeds; tables show "
                         "the mean ± the spread."],
                ["PR-AUC", "How well a model ranks the articles the reader wants above the rest, over all thresholds. 1 is "
                           "perfect; a random order scores the share of positives (about 0.27 here)."],
                ["precision, recall, F1", "Of the articles a model picks, the share the reader wants (precision); of the "
                                          "articles the reader wants, the share picked (recall). F1 combines the two."],
                ["Cohen's κ", "Agreement beyond chance: 0 is chance level, 1 complete agreement."],
                ["MLP", "A neural network that sees each article's own features only, no graph."],
                ["GCN", "Graph convolutional network: each article's representation mixes in its neighbours'."],
                ["TransformerConv", "A graph network with attention: it learns how much each neighbour counts."],
                ["label propagation", "Spreads the known labels to neighbouring articles along the `similar` edges."],
                ["freeze", f"The moment collection stopped for v1 ({freeze}). Later articles are for the feed app only."],
                ["v1 (results_v1)", "The course project: the frozen articles, graph v1, the models trained on persona labels "
                                    "and scored on the reader's ratings."],
                ["v2", "The feed app's second version, trained on the reader's ratings and the persona labels, compared with v1 on "
                       "new articles."],
                ["interleaving", "The feed mixes two versions' picks fairly (team draft); the version whose picks the reader "
                                 "likes more wins."],
            ]))

    # ------------------------------------------------------------------ pipeline
    def pipeline_page() -> None:
        st.title("Pipeline: reproduce v1")
        t = st.tabs(["Summary", "Run"], key="pipeline_tab", on_change="rerun")
        if t[0].open:
            with t[0]:
                st.markdown(f"""
The **Run** tab reruns every stage of v1 from the shipped inputs into `{RERUN}/`. The shipped results, and everything
the other pages show, stay as they are. The last stage compares each output with the shipped one; its verdict is at the
end of the log (*20 of 20 outputs identical* when everything matches).

- **No API calls.** Entities, topics and persona labels are rebuilt from the saved model answers (the caches), and the API
  key is withheld.
- **Strictly v1.** Only articles collected up to the freeze. The entity review (stages 14 and 15) is the one part that
  runs on all articles, as on the Entity validation page.
- **About 8 minutes.** By default training is the quick run: MLP, GCN and TransformerConv, with every setting and seed
  (the models the later stages need). **All 11 models** take about 25 minutes, most of it gradient boosting. You can
  browse the other pages meanwhile.
- **Not rerun:** collecting the feeds and downloading the articles (the feeds and pages have changed since), and the feed
  app's versions.
- The same run in a terminal: `uv run python run_all.py --pipeline`.
""")
                st.markdown(md_table(["stage", "what it does"], [
                    ["1. v1 items and the rerun's configs", "picks the articles collected up to the freeze; copies the configs "
                                                            f"with their paths pointing into `{RERUN}/`"],
                    ["2–4. entities, topics, persona labels", "rebuilt from the caches; an article without a cached answer stops the run"],
                    ["5. split", "the 150 newest articles per source, then 60 / 15 / 25 by date"],
                    ["6. embeddings", "reuses the shipped embeddings (or recomputes them)"],
                    ["7. graph v1", "builds the graph, its statistics and figures"],
                    ["8. training and test scoring", "trains the models with every setting and seed, chooses on validation, "
                                                     "scores the test articles once"],
                    ["9–11. explanations and agreement", "connected vs. isolated articles, TransformerConv attention, "
                                                         "persona–reader agreement"],
                    ["12–13. entity validation", "spaCy comparison and the expert check, on v1's entities"],
                    ["14–15. entity review, all articles", "the boilerplate rule and the review fixes"],
                    ["16. comparison", "each output against the shipped one: identical, close (within 1e-4) or differs; "
                                       "run times, dates and git commits ignored"],
                ]))
        if t[1].open:
            with t[1]:
                run_panel()
                s = pipeline_status()
                if s and s["state"] != "running" and LOG.exists():
                    with st.expander("Full log"):
                        st.code(LOG.read_text(encoding="utf-8", errors="replace"), language=None)

    @st.fragment(run_every=2)
    def run_panel() -> None:
        s = pipeline_status()
        running = bool(s and s["state"] == "running")
        c = st.columns([2, 2, 3], vertical_alignment="center")
        all_models = c[2].checkbox("All 11 models (about 17 minutes more)", disabled=running,
                                   help="Off: the quick run, MLP, GCN and TransformerConv; the comparison then covers those three.")
        embed = c[2].checkbox("Recompute the embeddings", disabled=running,
                              help="Downloads nomic-ai/modernbert-embed-base (about 600 MB) and embeds 1,986 items. "
                                   "Off: the shipped embeddings are reused.")
        c[0].button("Run the pipeline", type="primary", disabled=running, on_click=start_pipeline, args=(embed, all_models),
                    width="stretch")
        c[1].button("Stop", disabled=not running, on_click=stop_pipeline, width="stretch")
        if not s:
            st.info("Not run yet on this machine.")
            return
        elapsed = (datetime.fromisoformat(s.get("finished_at") or now()) - datetime.fromisoformat(s["started_at"])).total_seconds()
        opts = s.get("options", {})
        took = "" if s["state"] == "stopped" else f" · {elapsed / 60:.1f} min"  # a stopped run has no end time
        msg = (f"started {s['started_at'][:16].replace('T', ' ')} UTC{took} · "
               f"{'all 11 models' if opts.get('all_models') else 'quick run (MLP, GCN, TransformerConv)'}"
               f"{' · embeddings recomputed' if opts.get('embed') else ''}")
        if running:
            st.info(f"Running · {msg}")
        elif s["state"] == "finished" and s.get("exit_code") == 0:
            st.success(f"Finished · {msg}")
        else:
            st.error(f"{'Failed' if s['state'] == 'finished' else 'Stopped'} · {msg}; see the log")
        icon = {"pending": "", "running": "▶", "done": "✓", "failed": "✗", "stopped": "■"}
        rows = []
        for k, stage in enumerate(s["stages"], 1):
            state = stage["state"] if running or stage["state"] != "running" else "stopped"
            secs = stage.get("seconds")
            if state == "running":
                secs = (datetime.fromisoformat(now()) - datetime.fromisoformat(stage["started_at"])).total_seconds()
            shown = f"{secs / 60:.1f}\u00a0min" if secs is not None and secs >= 60 else (f"{secs:.0f}\u00a0s" if secs is not None else "")
            name = f"**{k}. {stage['name']}**" if state == "running" else f"{k}. {stage['name']}"
            rows.append([icon.get(state, ""), name, shown])
        left, right = st.columns([2, 3])
        left.markdown(md_table(["", "stage", "time"], rows, right=(2,)))
        log = LOG.read_text(encoding="utf-8", errors="replace").splitlines() if LOG.exists() else []
        right.code("\n".join(log[-30:]) or "(empty)", language=None)
        right.caption(f"last 30 lines of `{LOG}` ({len(log)} lines; the full log is below when the run ends)")
        if st.session_state.get("pipeline_running") and not running:
            st.session_state.pipeline_running = False
            st.rerun(scope="app")  # show the full log
        st.session_state.pipeline_running = running

    # ------------------------------------------------------------------ data and labels
    def data_page() -> None:
        st.title("Data and labels")
        model, persona, question = labels_cfg["model"], labels_cfg["persona_file"], labels_cfg["prompt_file"]
        t = st.tabs(["Summary", "Split", "Sources", "Persona vs. reader"])
        with t[0]:
            st.markdown(f"""
**Articles.** 37 RSS feeds chosen by hand: tech and AI (OpenAI, Hugging Face, DeepMind and others), world news,
business, science, environment, health, history, philosophy and social science. Collection stopped at the freeze
({freeze}) with 1,986 articles, and the main text of each article's page was downloaded. Articles collected later belong
to the feed app only.

**Split.** The 150 newest articles per source are kept (1,457). Within each source, by date: the oldest 60% for
training, the next 15% for validation (choosing settings) and the newest 25% for the test. 18 articles are left out
(Pew report section pages and duplicate cross-posts), which leaves 1,439: 851 train, 224 validation and 364 test.

**Two kinds of labels.**
- **Persona labels** (training and validation). The decision model **`{model}`** (OpenRouter's decisions API: it returns
  a probability for each fixed answer instead of free text) reads a written description of the reader, the persona
  (`{persona}`), and each article: source, title and text up to 2,500 words. It answers *more like this*, *neutral* or
  *show less* (question: `{question}`). The models learn *more like this* against the rest. The answers are cached, so the
  rerun needs no API calls.
- **Reader ratings** (test). The reader rated all 364 test articles in a rating form that shows the same text. They are
  the main test labels and are never used for training or as features.

**How well the persona stands in for the reader.** On the test articles, persona and reader agree on 71.7% of articles
for *more like this* against the rest (Cohen's κ = 0.29), and on 53.3% with all three answers (κ = 0.16). Much of the
gap is news: the reader marks 69 articles *show less*, 38 of them from the BBC's sections, Al Jazeera, Guardian World
and Pew, and the persona says *neutral* to 58 of the 69 (it says *show less* to 22 articles in all). This agreement
limits what models trained on persona labels can reach on the reader's ratings.

**Tabs.** *Split*: articles per source and labels per split. *Sources*: the 37 feeds. *Persona vs. reader*: the two label
sets side by side, agreement and counts per source.
""")
        with t[1]:
            table("report/tables/split_v1_stats.md")
        with t[2]:
            feeds = load_yaml(Path("config/feeds.yml"))["feeds"]
            st.markdown(md_table(["id", "name", "feed URL"], [[f["id"], f["name"], f["url"]] for f in feeds]))
            st.caption("`config/feeds.yml`")
        with t[3]:
            st.markdown(f"Persona labels come from the decision model **`{model}`**, given the persona `{persona}` and the "
                        f"question `{question}`. They are the training and validation labels; the reader's ratings on the "
                        "test articles are the main test labels and never enter training or features.")
            with st.expander(f"The persona (`{persona}`)"):
                st.markdown(text(persona) or f"`{persona}` is missing.")
            table("report/tables/persona_reader_agreement.md")

    # ------------------------------------------------------------------ graph
    def graph_page() -> None:
        st.title("Graph v1")
        t = st.tabs(["Summary", "Statistics", "Figures"])
        with t[0]:
            st.markdown("""
**What the graph is.** Every article is a node, and so is every source (feed), every entity (a person, organization,
product or place mentioned in the articles) and every topic. Edges link each article to its source, to the entities it
mentions, to its 1–3 topics, and to its 5 most similar articles by text embedding (`similar` edges, cosine at least
0.75). Each article node carries its text embedding as features. Labels are not in the graph: the train, validation and
test articles are all in it, and the models see only the training labels. Graph models (GCN, TransformerConv) pass
information along the edges, so an article's prediction can draw on its neighbours.

**Size.** 4,013 nodes: 1,439 articles, 37 sources, 2,508 entities (those mentioned by at least 2 articles) and 29
topics; 22,296 edges. Everything is one connected piece: a path between any two nodes takes at most 7 steps and 3.76
on average (article → entity → article is 2 steps).

**What stands out.**
- **A few hubs make most of the links.** Half the entities (1,247 of 2,508) link exactly 2 articles, while *United
  States* links 398.
  Through shared entities the median article reaches 163 other articles, through topics 176, but through `similar`
  edges only 6: entity and topic neighbourhoods are broad, `similar` edges are selective.
- **Few isolated articles.** 59 articles (4.1%) share no entity with another article and 50 (3.5%) have no `similar`
  edge, but every article shares a topic, so none is cut off once all edge types count.
- **Most links cross sources.** Links stay within a source more often than chance (19% for entities and 20% for topics,
  against 5% with the sources shuffled; p = 0.0002), but about 80% connect different sources: information the source
  alone does not carry. `similar` edges are the exception: 55% stay within a source.
- **The edge types overlap.** 66% of `similar` pairs also share an entity and 80% share a topic.
- **Chi-square tests.** The mix of entity types depends strongly on the source (Cramér's V = 0.36): tech blogs mention
  products, history sources places. People rarely link articles: only 8% of person entities appear in 2 or more
  articles, against 18–31% of the other types.

**Tabs.** *Statistics*: counts, degrees and isolated articles (built with the graph), then connectivity, links per edge
type, homophily, centrality and the chi-square tests (from the statistics notebook, `notebooks/graph_stats.ipynb`).
*Figures*: a drawing of the graph and the degree distributions.
""")
        with t[1]:
            st.subheader("Counts, degrees and isolated articles")
            table("report/tables/graph_v1_stats.md", "written by `pnews.graph`")
            st.subheader("Structure and tests")
            table("report/tables/graph_v1_analysis.md", "written by `notebooks/graph_stats.ipynb`")
        with t[2]:
            for f in ("report/figures/graph_v1_network.png", "report/figures/graph_v1_degree.png"):
                if Path(f).exists():
                    st.image(f, caption=f"`{f}`")

    # ------------------------------------------------------------------ results
    def results_page() -> None:
        st.title("Model results (results_v1)")
        t = st.tabs(["Summary", "Test", "Validation (model selection)"])
        with t[0]:
            st.markdown("""
**What is predicted.** For each test article: would the reader mark it *more like this*? That is the positive class,
against *neutral* and *show less* together: 100 of the 364 test articles for the reader, 101 for the persona.

**The models.** Eleven, each trained with 5 random seeds:
""")
            st.markdown(md_table(["model", "what it uses"], [
                ["source_only", "the source alone (a baseline: some sources are mostly wanted)"],
                ["logreg_emb, logreg_emb_src_topics", "logistic regression on the text embedding (plus source and topics)"],
                ["random_forest_emb, random_forest_emb_src_topics", "random forest, the same features"],
                ["gradient_boosting_emb, gradient_boosting_emb_src_topics", "gradient-boosted trees, the same features"],
                ["label_propagation", "spreads the training labels along the `similar` edges"],
                ["mlp", "a neural network on each article's own features: the graph models' network without the graph"],
                ["gcn", "graph convolutional network: each article combines its neighbours' features"],
                ["transformer", "TransformerConv: like GCN, but it learns how much attention each neighbour gets"],
            ]))
            st.markdown("""
**How they were trained and tested.** All models learn from the persona labels of the training articles. For each
model, the setting with the best mean validation PR-AUC is chosen and the decision threshold is tuned on validation.
Then the test articles are scored once, and the same predictions are compared with two label sets: the reader's ratings
(the main result) and the persona labels (how well a model imitates the labels it learned from).

**How to read the tables.** PR-AUC measures how well a model ranks the wanted articles above the rest over all
thresholds (a random order scores about 0.27). F1, precision and recall are measured at the chosen threshold; κ is
agreement beyond chance. "±" is the spread over the 5 seeds.

**Findings.**
- **Reader's ratings:** the random forest on embedding, source and topics is best (PR-AUC 0.506, F1 0.490). The graph
  models do not beat the best simple models: GCN reaches 0.485, behind both random forests and the gradient-boosted trees
  on embedding, source and topics (0.494–0.506) but above the MLP's 0.434, so the graph adds something to that network.
  TransformerConv reaches 0.419.
- **The persona caps the models.** The persona labels themselves (the first row) predict the reader about as well as
  the best model (F1 0.488): models trained on persona labels learn the persona, not the reader.
- **Persona labels:** the models imitate the persona well, and here the graph helps: GCN is best (PR-AUC 0.822,
  against the MLP's 0.785).
- **Validation** scores are higher (PR-AUC 0.80–0.92) because validation uses persona labels, the labels the models
  learn from.

**v1 and v2.** This page is results_v1, the course result (v1). The feed app's v2 was trained on the reader's own
ratings, these test ratings included, so it is compared with v1 on new articles on the Feed app page, not here. That
page's *v1 vs. v2 models* tab sets these models next to v2's, each scored as it was trained.
""")
        with t[1]:
            table("report/tables/results_v1.md", "the test split, scored once in the final run")
        with t[2]:
            table("report/tables/results_v1_validation.md")

    # ------------------------------------------------------------------ explanations
    def explain_page() -> None:
        st.title("Explanations")
        t = st.tabs(["Summary", "TransformerConv attention", "Connected vs. isolated items"])
        with t[0]:
            st.markdown("""
Two questions about the graph models, answered from the saved test predictions (nothing is scored again).

**1. What does TransformerConv look at?** TransformerConv learns a weight, its *attention*, for each of an article's
neighbours: its source, entities, topics and similar articles. The first table compares the share of attention each
neighbour type gets with its share of the edges (what equal weights would give). In the last layer, sources get 39% of
the attention while making up 8% of the edges, and entities 12% while making up 42%: the model leans on the source and
on similar articles, much less on entities. The examples list the top neighbours of five test articles chosen by fixed
rules (two hits, a miss, a false alarm and an article that shares no entity). Attention shows what the model weighted,
not why a label is right.

**2. Does the graph help articles with few links?** This was midterm feedback. 14 test articles share no entity with any
other article, and 14 have no `similar` edge. The table measures how far GCN and TransformerConv move each prediction
away from the MLP (the same network without the graph), for these articles and for the connected ones. Isolated
articles are moved at least as much as connected ones (GCN: 0.14 against 0.13 for articles without a shared entity),
because every article still gets messages from its source and topics. With 14 articles, the accuracy differences say
little, so they are a footnote.
""")
        with t[1]:
            table("report/tables/results_v1_attention.md")
        with t[2]:
            table("report/tables/results_v1_sparsity.md")

    # ------------------------------------------------------------------ entity validation
    def entities_page() -> None:
        st.title("Entity validation")
        llm = load_yaml(Path("config/enrich.yml"))["model"]
        t = st.tabs(["Summary", "1. Expert check", "2. spaCy comparison", "3. Review fixes", "4. Boilerplate rule"])
        with t[0]:
            st.markdown(f"""
**What entities are.** The people, organizations, products and places an article mentions. An LLM (`{llm}`) lists them,
and code keeps an entity only if it appears in the article's text. They become graph nodes, so two articles that
mention the same entity are linked. The midterm feedback asked how accurate they are; four steps check and clean them.

1. **Expert check.** The author judged 371 entities from a random sample of 50 articles: 98.1% are real entities, and
   91.6% are fully correct (right name and type). On 20 of the articles the author also listed every entity the LLM
   missed: the LLM finds 90.1% of them (recall).
2. **spaCy comparison.** A standard named-entity model (spaCy `en_core_web_sm`) as a reference. On all 1,986 articles it
   finds 70% of the LLM's entities. On the 20 hand-checked articles the LLM is far more precise (99.0% against 57.8%)
   and finds more (recall 90.1% against 76.6%).
3. **Review fixes.** Rule checks list likely mistakes: the same name with different types, and near-duplicate names.
   The author approved 25 merges and 63 type fixes.
4. **Boilerplate rule.** Some mentions come from page furniture repeated across a site, such as "Internet Explorer" from
   Nature's browser banner. A line that appears in 5 or more articles of the same source no longer counts as evidence,
   which removes 566 mentions.

**What changed.** Steps 1 and 2 check v1's entities as v1 used them. Steps 3 and 4 run on all articles (v1's and the
feed app's) and write a separate, cleaned file for the feed app. v1's entities and results are unchanged. The feed's
v2 was trained before the clean-up (its model uses the text embedding only); the cleaned entities come in with the next
version, v3.
""")
        with t[1]:
            table("report/tables/entity_validation.md")
        with t[2]:
            table("report/tables/entity_spacy_agreement.md")
        with t[3]:
            table("report/tables/entity_rules.md")
        with t[4]:
            table("report/tables/entity_boilerplate.md")

    # ------------------------------------------------------------------ configs
    def configs_page() -> None:
        st.title("Configs")
        files = sorted(Path("config").glob("*.yml"))
        t = st.tabs(["Summary", "Files"])
        with t[0]:
            dec, enrich, emb = (load_yaml(Path(f"config/{n}.yml")) for n in ("decisions", "enrich", "embed"))
            st.markdown("Every setting the pipeline reads lives in `config/`, so a run is described by these files and "
                        "the data. The *Files* tab shows each one as it is.")
            st.markdown(md_table(["file", "what it sets", "read by"], [
                ["feeds.yml", "the 37 RSS feeds: id, name and URL", "collect"],
                ["enrich.yml", f"entity extraction: the LLM (`{enrich['model']}`), prompt version, input cut, and the "
                               "boilerplate rule for the feed's entities", "enrich"],
                ["entity_aliases.yml", "other names merged into one entity (US → United States)", "enrich"],
                ["entity_fixes.yml", "the review fixes the author approved (merges, type fixes); the feed's entities only",
                 "enrich"],
                ["decisions.yml", f"the decision models: topics (`{dec['topics']['model']}`) and persona labels "
                                  f"(`{dec['labels']['model']}`), with their prompts", "topics, label"],
                ["topics.yml", "the 29 topics and their descriptions", "topics"],
                ["split.yml", "the freeze, the 150 newest articles per source, the 60 / 15 / 25 split by date", "split"],
                ["exclude.yml", "articles left out by hand (Pew report section pages, duplicate cross-posts)", "graph, agreement"],
                ["rating.yml", "the reader's rating form for the test articles", "rating form, agreement"],
                ["embed.yml", f"the text embedding model (`{emb['model']}`, pinned revision) and the text it reads", "embed"],
                ["graph.yml", "graph v1: entities in 2+ articles, `similar` edges (5 nearest, cosine ≥ 0.75), seed", "graph"],
                ["models.yml", "the 11 models, their setting grids, the 5 seeds and the selection rule", "train"],
                ["audit.yml", "entity validation: sample sizes and seed, the spaCy model, rule-check thresholds", "audit"],
                ["feed.yml", "the feed app: versions, discovery slot, weight of a reader rating", "feed app (extension)"],
            ]))
            unknown = sorted({p.name for p in files} - {
                "feeds.yml", "enrich.yml", "entity_aliases.yml", "entity_fixes.yml", "decisions.yml", "topics.yml",
                "split.yml", "exclude.yml", "rating.yml", "embed.yml", "graph.yml", "models.yml", "audit.yml", "feed.yml"})
            if unknown:
                st.caption("Also in config/: " + ", ".join(f"`{n}`" for n in unknown))
        with t[1]:
            name = st.selectbox("Config file", [p.name for p in files])
            st.caption(f"`config/{name}`")
            st.code(text(f"config/{name}") or "", language="yaml")

    first = os.environ.get("PNEWS_DASHBOARD_PAGE", "overview")  # the page that opens first (tests open each page so)
    page = lambda fn, title, icon, url: st.Page(fn, title=title, icon=icon, url_path=url, default=url == first)  # noqa: E731
    pages = {
        "Project": [page(overview, "Overview", "🏠", "overview"), page(pipeline_page, "Pipeline", "▶️", "pipeline")],
        "Results (v1)": [page(data_page, "Data and labels", "🗂️", "data"), page(graph_page, "Graph", "🕸️", "graph"),
                         page(results_page, "Model results", "📊", "results"),
                         page(explain_page, "Explanations", "🔍", "explanations"),
                         page(entities_page, "Entity validation", "🏷️", "entities")],
        "Experimental extension": [page("app/feed.py", "Feed app: v1 vs. v2", "📰", "feed")],
        "Reference": [page(configs_page, "Configs", "⚙️", "configs")],
    }
    st.navigation(pages).run()


PIPELINE_DOT = """
digraph {
  rankdir=LR; nodesep=0.3; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#bdbdbd", fillcolor="#f5f5f5",
        margin="0.18,0.1"];
  edge [color="#9e9e9e", arrowsize=0.7];
  collect [label="1. Collect\\narticles and text"];
  describe [label="2. Describe\\nentities, topics,\\nembeddings"];
  g [label="3. Graph\\nsplit and link"];
  train [label="4. Train\\n11 models"];
  test [label="5. Test\\nscored once"];
  explain [label="6. Explain\\nand check"];
  persona [label="persona labels", fillcolor="#e3f2fd", color="#90caf9"];
  reader [label="reader ratings", fillcolor="#fff8e1", color="#ffd54f"];
  feedapp [label="feed app\\nv1 vs. v2", style="rounded,dashed", fillcolor="white"];
  collect -> describe -> g -> train -> test -> explain;
  persona -> train; reader -> test;
  test -> feedapp [style=dashed];
  {rank=same; train; persona}
  {rank=same; test; reader}
}
"""


# =============================================================================== entry point


def cli() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--pipeline", action="store_true", help="rerun v1 end to end in this terminal instead of opening the dashboard")
    ap.add_argument("--all-models", action="store_true",
                    help=f"with --pipeline: train all 11 models (default: the quick run, {', '.join(QUICK_MODELS)})")
    ap.add_argument("--embed", action="store_true", help="with --pipeline: recompute the embeddings instead of reusing the shipped ones")
    ap.add_argument("--port", type=int, default=8501, help="dashboard port (default 8501)")
    ap.add_argument("--job", action="store_true", help=argparse.SUPPRESS)  # started by the dashboard; output already goes to the log
    args = ap.parse_args()
    os.chdir(REPO)
    if args.pipeline:
        if not args.job:
            s = pipeline_status()
            if s and s["state"] == "running":
                print(f"a rerun is already running (pid {s['pid']}); see {LOG}", file=sys.stderr)
                return 1
            RERUN.mkdir(parents=True, exist_ok=True)
            log = LOG.open("w", encoding="utf-8")
            sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
        return run_pipeline(args)
    return open_dashboard(args.port)


def open_dashboard(port: int) -> int:
    """`streamlit run` this file, then open the browser once the server answers."""
    import urllib.request
    import webbrowser

    url = f"http://localhost:{port}"
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(REPO / "run_all.py"), "--server.port", str(port),
                          "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=REPO)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
            print(f"\nDashboard: {url}  (Ctrl+C to stop)\n", flush=True)
            webbrowser.open(url)
            break
        except OSError:
            if p.poll() is not None:
                return p.returncode
            time.sleep(0.5)
    try:
        return p.wait()
    except KeyboardInterrupt:
        p.terminate()
        return p.wait()


if __name__ == "__main__":
    from streamlit import runtime

    if runtime.exists():  # run by `streamlit run`
        dashboard()
    else:
        sys.exit(cli())
