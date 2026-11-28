"""Persona–reader agreement on the test items: how well the persona labels match the reader.

Compares the persona labels (data/labels/persona_labels.jsonl) with the reader's ratings
(data/ratings/ratings.jsonl, last rating per item) on the test items of the split, minus the
exclusion list (config/exclude.yml). Reports
coverage, timing, the 3-class confusion matrix, accuracy and Cohen's kappa for 3 classes and for
the binary main task (more_like_this vs. rest), and per-source counts.

The persona labels used as a predictor of the reader are also a reference line for the models:
the models learn from persona labels, so this is what "copying the persona perfectly" scores.

Output:
    report/tables/persona_reader_agreement.md

Usage:
    uv run python -m pnews.agreement
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pnews import rating

LABELS = ("more_like_this", "neutral", "show_less")
POSITIVE = "more_like_this"


def cohen_kappa(y: list, p: list) -> float:
    n = len(y)
    po = sum(a == b for a, b in zip(y, p)) / n
    cy, cp = Counter(y), Counter(p)
    pe = sum(cy[k] * cp[k] for k in set(y) | set(p)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def binary_scores(y: list[str], p: list[str]) -> dict:
    yb = [a == POSITIVE for a in y]
    pb = [b == POSITIVE for b in p]
    tp = sum(a and b for a, b in zip(yb, pb))
    prec = tp / sum(pb) if sum(pb) else 0.0
    rec = tp / sum(yb) if sum(yb) else 0.0
    return {"accuracy": sum(a == b for a, b in zip(yb, pb)) / len(yb), "kappa": cohen_kappa(yb, pb),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "reader_pos": sum(yb), "persona_pos": sum(pb)}


def compare(split_rows: list[dict], ratings: dict[str, dict], persona: dict[str, str],
            excluded: dict[str, str] | None = None) -> dict:
    excluded = excluded or {}
    all_test = {r["item_id"] for r in split_rows if r["split"] == "test"}
    test = sorted(all_test - excluded.keys())
    src = {r["item_id"]: r["source_id"] for r in split_rows}
    ids = [i for i in test if i in ratings and i in persona]
    y = [ratings[i]["rating"] for i in ids]
    p = [persona[i] for i in ids]
    per_source = defaultdict(Counter)
    for i, a, b in zip(ids, y, p):
        c = per_source[src[i]]
        c["n"] += 1
        c["reader_pos"] += a == POSITIVE
        c["persona_pos"] += b == POSITIVE
        c["reader_show_less"] += a == "show_less"
        c["persona_show_less"] += b == "show_less"
    secs = [ratings[i]["seconds_on_item"] for i in ids if ratings[i].get("seconds_on_item") is not None]
    return {
        "n_test": len(test), "n_rated": sum(i in ratings for i in test), "n_compared": len(ids),
        "n_rated_outside_test": len(ratings.keys() - all_test),
        "n_excluded": len(all_test & excluded.keys()),
        "reader_counts": Counter(y), "persona_counts": Counter(p),
        "confusion": Counter(zip(y, p)),
        "accuracy3": sum(a == b for a, b in zip(y, p)) / len(ids) if ids else 0.0,
        "kappa3": cohen_kappa(y, p) if ids else 0.0,
        "binary": binary_scores(y, p) if ids else {},
        "seconds_median": statistics.median(secs) if secs else None,
        "seconds_under_3": sum(s < 3 for s in secs),
        "per_source": per_source,
    }


def table(res: dict, n_rows: int) -> str:
    b = res["binary"]
    lines = ["# Persona–reader agreement (test items)", "",
             f"Test items {res['n_test']} ({res['n_excluded']} more on the exclusion list, left out); rated {res['n_rated']}; "
             f"compared {res['n_compared']}; ratings outside test "
             f"{res['n_rated_outside_test']}; rating rows {n_rows} (re-ratings: the last one counts). Time per item: "
             f"median {res['seconds_median']:.1f} s, {res['seconds_under_3']} items under 3 s.", "",
             "| | " + " | ".join(f"persona: {l}" for l in LABELS) + " | reader total |",
             "|---|" + "---:|" * (len(LABELS) + 1)]
    for a in LABELS:
        row = [res["confusion"][(a, c)] for c in LABELS]
        lines.append(f"| reader: {a} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    lines.append("| persona total | " + " | ".join(str(res["persona_counts"][c]) for c in LABELS) +
                 f" | {res['n_compared']} |")
    lines += ["", "| task | accuracy | Cohen's κ |", "|---|---:|---:|",
              f"| 3 classes | {res['accuracy3']:.3f} | {res['kappa3']:.3f} |",
              f"| binary (more_like_this vs. rest) | {b['accuracy']:.3f} | {b['kappa']:.3f} |", "",
              f"Persona labels as a predictor of the reader's more_like_this: precision {b['precision']:.3f}, "
              f"recall {b['recall']:.3f}, F1 {b['f1']:.3f} (reader {b['reader_pos']}, persona {b['persona_pos']}).", "",
              "| source | n | reader more_like_this | persona more_like_this | reader show_less | persona show_less |",
              "|---|---:|---:|---:|---:|---:|"]
    for s, c in sorted(res["per_source"].items(), key=lambda kv: (-kv[1]["reader_pos"], -kv[1]["n"], kv[0])):
        lines.append(f"| {s} | {c['n']} | {c['reader_pos']} | {c['persona_pos']} | {c['reader_show_less']} | "
                     f"{c['persona_show_less']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rating-config", type=Path, default=Path("config/rating.yml"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels/persona_labels.jsonl"))
    ap.add_argument("--exclude", type=Path, default=Path("config/exclude.yml"), help="items left out of scoring")
    ap.add_argument("--out", type=Path, default=Path("report/tables/persona_reader_agreement.md"))
    args = ap.parse_args(argv)
    cfg = rating.load_config(args.rating_config)
    with Path(cfg["split_file"]).open(encoding="utf-8") as fh:
        split_rows = [json.loads(l) for l in fh if l.strip()]
    ratings_path = Path(cfg["ratings_file"])
    ratings = rating.load_ratings(ratings_path)
    with ratings_path.open(encoding="utf-8") as fh:
        n_rows = sum(1 for l in fh if l.strip())
    with args.labels.open(encoding="utf-8") as fh:
        persona = {r["item_id"]: r["label"] for r in map(json.loads, fh) if r.get("label")}
    from pnews.exclude import load_exclusions
    res = compare(split_rows, ratings, persona, load_exclusions(args.exclude))
    out = table(res, n_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out, encoding="utf-8")
    print(out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
