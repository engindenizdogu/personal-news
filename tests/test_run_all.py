"""Tests for run_all.py: the rerun's comparison with the shipped files, the dashboard's tables, and
every dashboard page. No pipeline run here (it takes ~30 min)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_all", ROOT / "run_all.py")
run_all = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_all)


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


TABLE = """# t

| model | F1 | seconds per run |
|---|---:|---:|
| a | 0.500 | 1.2 |

| model | seconds | note |
|---|---:|---|
| b | 3.0 | x |
"""


def test_mask_md_blanks_only_run_time_columns():
    slower = TABLE.replace("1.2", "9.9").replace("| 3.0 |", "| 4.0 |")
    assert run_all.mask_md(TABLE) == run_all.mask_md(slower)
    assert run_all.mask_md(TABLE) != run_all.mask_md(TABLE.replace("0.500", "0.501"))
    assert run_all.mask_md(TABLE) != run_all.mask_md(TABLE.replace("| x |", "| y |"))
    assert "| a | 0.500 |…|" in run_all.mask_md(TABLE)


def test_strip_volatile_drops_timings_dates_and_commits_at_any_depth():
    x = {"created_at": "t", "meta": {"git_commit": "abc", "version": "v1"}, "runs": [{"seconds": 1.0, "f1": 0.5}]}
    assert run_all.strip_volatile(x) == {"meta": {"version": "v1"}, "runs": [{"f1": 0.5}]}


def test_rows_compare_only_v1_items_and_name_the_ones_that_differ(tmp_path):
    shipped = _jsonl(tmp_path / "shipped.jsonl", [{"item_id": "a", "x": 1}, {"item_id": "b", "x": 2},
                                                  {"item_id": "later", "x": 3}])  # a feed item, not in v1
    rerun = _jsonl(tmp_path / "rerun.jsonl", [{"item_id": "b", "x": 2}, {"item_id": "a", "x": 1, "created_at": "now"}])
    res = run_all.compare_one("t", shipped, rerun, "rows", {"a", "b"})
    assert res["result"] == "identical" and res["detail"] == "2 rows"
    _jsonl(rerun, [{"item_id": "a", "x": 1}, {"item_id": "b", "x": 5}])
    res = run_all.compare_one("t", shipped, rerun, "rows", {"a", "b"})
    assert res["result"] == "differs" and "1 of 2 rows differ (e.g. b)" in res["detail"] and '"x": 5' in res["diff"]
    _jsonl(rerun, [{"item_id": "a", "x": 1}])  # an item lost (no cached answer)
    assert run_all.compare_one("t", shipped, rerun, "rows", {"a", "b"})["result"] == "differs"
    assert run_all.compare_one("t", shipped, tmp_path / "none.jsonl", "rows", {"a"})["result"] == "missing"
    assert run_all.compare_one("t", tmp_path / "none.jsonl", rerun, "rows", {"a"})["result"] == "not shipped"


def test_predictions_compare_scores_and_decisions(tmp_path):
    rows = [{"model": m, "seed": s, "item_id": i, "score": 0.25 * k, "pred": int(k > 1)}
            for k, (m, s, i) in enumerate([("gcn", 1, "a"), ("gcn", 1, "b"), ("mlp", 1, "a"), ("mlp", 1, "b")])]
    shipped = _jsonl(tmp_path / "s.jsonl", rows)
    rerun = _jsonl(tmp_path / "r.jsonl", rows[::-1])
    assert run_all.compare_one("p", shipped, rerun, "predictions", set())["result"] == "identical"
    _jsonl(rerun, [{**r, "score": r["score"] + 1e-6} if r["model"] == "gcn" else r for r in rows])
    res = run_all.compare_one("p", shipped, rerun, "predictions", set())
    assert res["result"] == "close" and "gcn 1.0e-06" in res["detail"] and "mlp" not in res["detail"].split(":")[1]
    _jsonl(rerun, [{**r, "pred": 1 - r["pred"]} if r["item_id"] == "a" and r["model"] == "mlp" else r for r in rows])
    res = run_all.compare_one("p", shipped, rerun, "predictions", set())
    assert res["result"] == "differs" and "decisions changed: 1" in res["detail"]


def test_text_and_json_compare_ignore_run_times(tmp_path):
    (tmp_path / "s.md").write_text(TABLE)
    (tmp_path / "r.md").write_text(TABLE.replace("1.2", "7.0"))
    assert run_all.compare_one("t", tmp_path / "s.md", tmp_path / "r.md", "text", set())["result"] == "identical"
    (tmp_path / "r.md").write_text(TABLE.replace("0.500", "0.480"))
    res = run_all.compare_one("t", tmp_path / "s.md", tmp_path / "r.md", "text", set())
    assert res["result"] == "differs" and res["detail"] == "2 changed lines" and "+| a | 0.480 |…|" in res["diff"]
    (tmp_path / "s.json").write_text(json.dumps({"f1": 0.5, "meta": {"created_at": "x", "git_commit": "a"}}))
    (tmp_path / "r.json").write_text(json.dumps({"meta": {"git_commit": "b", "created_at": "y"}, "f1": 0.5}))
    assert run_all.compare_one("j", tmp_path / "s.json", tmp_path / "r.json", "json", set())["result"] == "identical"


def test_quick_run_compares_only_the_models_it_trained(tmp_path):
    """The quick run trains MLP, GCN and TransformerConv; the other models' shipped results are left out."""
    quick = set(run_all.QUICK_MODELS)
    rows = [{"model": m, "seed": 1, "item_id": "a", "score": 0.5, "pred": 1} for m in ("logreg_emb", "mlp", "gcn", "transformer")]
    shipped = _jsonl(tmp_path / "s.jsonl", rows)
    rerun = _jsonl(tmp_path / "r.jsonl", rows[1:])
    assert run_all.compare_one("p", shipped, rerun, "predictions", set())["result"] == "differs"
    res = run_all.compare_one("p", shipped, rerun, "predictions", set(), quick)
    assert res["result"] == "identical" and "gcn, mlp, transformer" in res["detail"]
    md = ("# t\n\n| model | F1 | seconds per run |\n|---|---:|---:|\n| *persona labels (reference)* | 0.4 | — |\n"
          "| logreg_emb | 0.4 | 0.0 |\n| mlp | 0.3 | 0.4 |\n| gcn | 0.4 | 3.6 |\n| transformer | 0.4 | 4.5 |\n")
    (tmp_path / "s.md").write_text(md)
    (tmp_path / "r.md").write_text(md.replace("| logreg_emb | 0.4 | 0.0 |\n", "").replace("| 3.6 |", "| 9.0 |"))
    assert run_all.compare_one("t", tmp_path / "s.md", tmp_path / "r.md", "text", set(), quick)["result"] == "identical"
    (tmp_path / "r.md").write_text(md.replace("| logreg_emb | 0.4 | 0.0 |\n", "").replace("| gcn | 0.4 |", "| gcn | 0.5 |"))
    assert run_all.compare_one("t", tmp_path / "s.md", tmp_path / "r.md", "text", set(), quick)["result"] == "differs"
    (tmp_path / "s.json").write_text(json.dumps({"persona_reference": {"f1": 0.4}, "models": {m: {"f1": 0.1} for m in ("logreg_emb", *quick)}}))
    (tmp_path / "r.json").write_text(json.dumps({"persona_reference": {"f1": 0.4}, "models": {m: {"f1": 0.1} for m in quick}}))
    assert run_all.compare_one("j", tmp_path / "s.json", tmp_path / "r.json", "json", set(), quick)["result"] == "identical"
    assert run_all.compare_one("j", tmp_path / "s.json", tmp_path / "r.json", "json", set())["result"] == "differs"


def test_every_compared_output_is_written_by_a_stage():
    """Each rerun path in COMPARE sits under a folder some stage writes to (catches a renamed output)."""
    written = {"enrichment", "topics", "labels", "splits", "embeddings", "report", "results", "audit", "config"}
    assert {r.split("/")[0] for _, _, r, _ in run_all.COMPARE} <= written
    assert all(Path(ROOT / s).exists() for _, s, _, _ in run_all.COMPARE if not s.startswith(("data/embeddings", "data/results")))


def test_dashboard_opens_read_only(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(run_all.FEED_ONLY, "0")  # restored afterwards; the dashboard sets it to 1 in this process
    app = AppTest.from_file(str(ROOT / "run_all.py"), default_timeout=60).run()
    assert not app.exception
    assert [m.label for m in app.metric][:3] == ["Sources", "Items in v1", "Graph items"]
    assert any("*v1 vs. v2 models* tab" in m.value for m in app.markdown)  # results_v1 against v2's candidates
    assert not app.button  # the overview has nothing to click that writes
    import os
    assert os.environ[run_all.FEED_ONLY] == "1"


def test_number_like_tells_numbers_from_text():
    for cell in ("12", "1,986", "0.462 ± 0.010", "16%", "38 / 38", "< 1e-300", "−0.073", "**4013**"):
        assert run_all.number_like(cell) is True, cell
    for cell in ("gcn", "2026-11-20", "1.4 min", "0 / 0 / 851 (202) + 224 (62)", "alpha=1.0"):
        assert run_all.number_like(cell) is False, cell
    assert run_all.number_like("—") is None and run_all.number_like("") is None


def test_tables_are_aligned_by_content():
    """Numbers right and text left in every table, whatever the file's own rule row says."""
    md = ("intro\n\n| model | F1 | when | note |\n|---|---|---|---|\n| **gcn** | 0.451 ± 0.013 | 2026-11-20 | — |\n"
          "| mlp | 38 / 38 | 2026-11-21 | 16% |\n\n- a list\n\n| a | b |\n|:-:|---:|\n| x \\| y | — |")
    out = run_all.align_tables(md).splitlines()
    assert out[3] == "|---|---:|---|---:|"     # a dash fits a number column
    assert out[-2] == "|---|---|"              # dashes only: left; an escaped pipe is not a column
    assert out[:3] == ["intro", "", "| model | F1 | when | note |"] and "- a list" in out
    t = run_all.md_table(["", "stage", "time"], [["✓", "1. a|b", "6 s"]], right=(2,)).splitlines()
    assert t[1] == "|---|---|---:|" and t[2] == "| ✓ | 1. a\\|b | 6 s |"
    assert run_all.md_table(["id", "n"], [["x", 3]]).splitlines()[1] == "|---|---:|"


PAGES = {"overview": "personal-news", "pipeline": "Pipeline: reproduce v1", "data": "Data and labels", "graph": "Graph v1",
         "results": "Model results (results_v1)", "explanations": "Explanations", "entities": "Entity validation",
         "configs": "Configs"}


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_on_its_summary(monkeypatch, page):
    """Each page renders without an error, starts with a Summary tab and has nothing to click that writes."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(run_all.FEED_ONLY, "0")  # restored afterwards
    monkeypatch.setenv("PNEWS_DASHBOARD_PAGE", page)
    app = AppTest.from_file(str(ROOT / "run_all.py"), default_timeout=60).run()
    assert not app.exception and app.title[0].value == PAGES[page]
    assert app.tabs[0].label == "Summary" and app.tabs[0].children
    assert not app.button  # the Pipeline page's buttons are on its Run tab, closed at first


def test_feed_page_opens_read_only_on_its_summary(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(run_all.FEED_ONLY, "0")
    app = AppTest.from_file(str(ROOT / "run_all.py"), default_timeout=60).run()
    app.switch_page("app/feed.py").run()
    assert not app.exception
    assert [t.label for t in app.tabs][:2] == ["Summary", "Feed"] and app.tabs[-1].label == "v1 vs. v2 models"
    assert any("The two model families" in m.value for m in app.tabs[0].markdown)
    assert not any(b.label in ("Fetch updates", "Train a new version") for b in app.button)

