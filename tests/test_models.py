"""Tests for the modelling code on a small synthetic graph (no real data, no real runs)."""

import json
import math

import numpy as np
import pytest
import torch

from pnews import evaluate, graph, train
from pnews.models import baselines, gnn
from pnews.models.data import prepare, to_torch_graph

N = 60


def synthetic(flip_labels: bool = False, seed: int = 0):
    """60 items, 3 sources, 4 topics, a few entities; label = more_like_this when embedding dim 0 > 0.
    Split by index: 0-35 train, 36-47 validation, 48-59 test."""
    rng = np.random.default_rng(seed)
    feeds = [{"id": s, "name": s.upper()} for s in ("a", "b", "c")]
    items, ents, topics, persona, ratings, split = [], [], [], [], {}, {}
    emb = rng.normal(size=(N, 8)).astype(np.float32)
    for k in range(N):
        iid = f"{k:016x}"
        src = "abc"[k % 3]
        pos = bool(emb[k, 0] > 0) != flip_labels
        items.append({"item_id": iid, "source_id": src, "title": f"t{k}", "published_at": f"2026-11-01T00:{k:02d}:00+00:00"})
        ents.append({"item_id": iid, "entities": [{"entity_id": f"organization:e{k % 7}", "name": f"E{k % 7}",
                                                   "type": "organization"}]})
        t = f"t{k % 4}"
        topics.append({"item_id": iid, "topics": [t], "probs": {f"t{j}": (0.9 if f"t{j}" == t else 0.1) for j in range(4)}})
        persona.append({"item_id": iid, "label": "more_like_this" if pos else "neutral",
                        "probs": {"more_like_this": 0.8 if pos else 0.2, "neutral": 0.2 if pos else 0.8, "show_less": 0.0}})
        split[iid] = "train" if k < 36 else "validation" if k < 48 else "test"
        if k >= 48:
            ratings[iid] = {"rating": "more_like_this" if (pos if k % 5 else not pos) else "show_less"}
    index = {i["item_id"]: k for k, i in enumerate(items)}
    hetero, nodes = graph.build_graph(items, ents, feeds, 1, split=split, topic_rows=topics,
                                      topic_list=[{"id": f"t{j}"} for j in range(4)], embeddings=(emb, index),
                                      similar={"k": 3})
    return prepare(hetero, nodes, persona, ratings)


@pytest.fixture(scope="module")
def data():
    return synthetic()


# ---------------------------------------------------------------- evaluate


def test_best_threshold_and_metrics():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    thr = evaluate.best_threshold(y, s)
    assert thr == 0.35  # predicts 0.35, 0.4, 0.8, 0.9 positive: F1 = 6/7; the highest threshold among ties
    m = evaluate.binary_metrics(y, s, thr)
    assert math.isclose(m["f1"], 6 / 7) and m["recall"] == 1.0 and m["predicted_positives"] == 4
    assert evaluate.best_threshold(np.zeros(3), s[:3]) == 0.5
    hard = evaluate.binary_metrics(y, s, None, pred=np.array([0, 0, 1, 1, 0, 0]))
    assert hard["precision"] == 1.0 and math.isclose(hard["recall"], 2 / 3)
    assert evaluate.mean_std([1.0, 3.0]) == (2.0, math.sqrt(2)) and evaluate.mean_std([2.0]) == (2.0, 0.0)


# ---------------------------------------------------------------- data


def test_prepare_masks_labels_features(data):
    assert data.n_items == N and [int(data.masks[s].sum()) for s in ("train", "validation", "test")] == [36, 12, 12]
    assert (data.reader_y[~data.masks["test"]] == -1).all() and (data.reader_y[data.masks["test"]] >= 0).all()
    assert data.features["emb"].shape == (N, 8) and data.features["emb_src_topics"].shape == (N, 8 + 3 + 4)
    row = data.features["emb_src_topics"][0]
    assert row[8:11].tolist() == [1, 0, 0] and row[11:].tolist() == [1, 0, 0, 0]  # source a, topic t0
    assert data.similar_edge_index.shape[1] == len(data.similar_weight) > 0


def test_labels_never_reach_features_or_graph():
    a, b = synthetic(), synthetic(flip_labels=True)
    assert (a.y != b.y).all()
    for k in a.features:
        assert np.array_equal(a.features[k], b.features[k])
    ga, gb = to_torch_graph(a.hetero), to_torch_graph(b.hetero)
    assert torch.equal(ga["edge_index"], gb["edge_index"]) and all(torch.equal(ga["xs"][t], gb["xs"][t]) for t in ga["xs"])


def test_missing_persona_label_fails():
    d = synthetic()
    with pytest.raises(ValueError, match="no persona label"):
        prepare(d.hetero, {"item": [{"id": "x", "source_id": "a", "split": "train"}]}, [], {})


def test_torch_graph_order_types_and_drop(data):
    g = to_torch_graph(data.hetero)
    assert g["order"] == ["item", "source", "entity", "topic"] and g["n_items"] == N
    assert g["num_nodes"] == N + 3 + 7 + 4
    assert set(g["edge_type_names"]) == {"item-from-source", "source-rev_from-item", "item-mentions-entity",
                                         "entity-rev_mentions-item", "item-about-topic", "topic-rev_about-item",
                                         "item-similar-item"}
    k = g["edge_type_names"].index("item-from-source")
    src, dst = g["edge_index"][:, g["edge_type"] == k]
    assert (src < N).all() and ((dst >= N) & (dst < N + 3)).all()  # items first, then sources
    g2 = to_torch_graph(data.hetero, drop_relations=["mentions", "similar"])
    assert not any("mentions" in n or "similar" in n for n in g2["edge_type_names"])


# ---------------------------------------------------------------- baselines


def test_source_only_smoothing(data):
    s = baselines.source_only(data, {"alpha": 0.0}, 0)
    tr = data.masks["train"]
    a = [k for k in range(N) if data.source_ids[k] == "a"]
    assert math.isclose(s[a[0]], data.y[[k for k in a if tr[k]]].mean())
    prior = data.y[tr].mean()
    s5 = baselines.source_only(data, {"alpha": 1e9}, 0)
    assert np.allclose(s5, prior)


@pytest.mark.parametrize("fn,params", [
    (baselines.logreg, {"features": "emb", "C": 1.0}),
    (baselines.random_forest, {"features": "emb_src_topics", "n_estimators": 50}),
    (baselines.gradient_boosting, {"features": "emb", "learning_rate": 0.1, "max_iter": 50, "max_leaf_nodes": 7,
                                    "min_samples_leaf": 5}),
])
def test_flat_baselines_learn_the_synthetic_rule(data, fn, params):
    s = fn(data, params, 626)
    assert s.shape == (N,) and ((0 <= s) & (s <= 1)).all()
    val = data.masks["validation"]
    assert evaluate.binary_metrics(data.y[val], s[val], 0.5)["pr_auc"] > 0.8
    assert np.array_equal(s, fn(data, params, 626))  # same seed, same scores


def test_label_propagation_spreads_train_labels():
    d = synthetic()
    # a 3-item chain on new edges: train positive 0 -- 40 (validation) -- 50 (test); item 59 isolated
    d.y[0] = 1
    d.similar_edge_index = np.array([[0, 40, 40, 50], [40, 0, 50, 40]])
    d.similar_weight = np.ones(4, dtype=np.float32)
    s = baselines.label_propagation(d, {"alpha": 0.9, "num_layers": 20}, 0)
    assert s[40] == pytest.approx(1.0) and s[50] == pytest.approx(1.0)  # only positive evidence reaches them
    assert s[59] == pytest.approx(d.y[d.masks["train"]].mean())        # nothing reaches it: train share


# ---------------------------------------------------------------- graph models


@pytest.mark.parametrize("kind", gnn.KINDS)
def test_graph_models_train_and_are_deterministic(data, kind):
    params = {"hidden": 16, "dropout": 0.0, "lr": 0.01, "layers": 2, "epochs": 60, "patience": 60, "heads": 4}
    s1, info = gnn.fit_predict(kind, data, params, 626)
    s2, _ = gnn.fit_predict(kind, data, params, 626)
    assert s1.shape == (N,) and np.allclose(s1, s2, atol=1e-6)
    val = data.masks["validation"]
    assert evaluate.binary_metrics(data.y[val], s1[val], 0.5)["pr_auc"] > 0.7
    assert 1 <= info["best_epoch"] <= info["epochs"] <= 60


def test_transformer_returns_attention_per_layer(data):
    params = {"hidden": 16, "dropout": 0.0, "lr": 0.01, "layers": 2, "epochs": 2, "patience": 5, "heads": 4}
    _, _, model, g = gnn.fit_predict("transformer", data, params, 1, return_model=True)
    logits, attention = model(g, return_attention=True)
    assert logits.shape == (N,) and len(attention) == 2
    ei, alpha = attention[0]
    assert alpha.shape == (ei.size(1), 4)  # one weight per edge (incl. self-loops) and head


def test_mlp_ignores_edges(data):
    params = {"hidden": 8, "dropout": 0.0, "lr": 0.01, "layers": 2, "epochs": 1, "patience": 1}
    _, _, model, g = gnn.fit_predict("mlp", data, params, 3, return_model=True)
    g_no_edges = {**g, "edge_index": g["edge_index"][:, :0], "edge_type": g["edge_type"][:0]}
    model.eval()
    assert torch.allclose(model(g), model(g_no_edges))


# ---------------------------------------------------------------- runner


CFG = {"version": "t", "graph_config": "-", "labels": "-", "rating_config": "-", "seeds": [1, 2],
       "selection_metric": "pr_auc", "neural": {"layers": 1, "epochs": 5, "patience": 5},
       "models": [{"name": "src", "kind": "source_only", "grid": {"alpha": [1.0, 5.0]}},
                  {"name": "lr", "kind": "logreg", "params": {"features": "emb"}, "grid": {"C": [0.01, 1.0]}},
                  {"name": "g", "kind": "gcn", "grid": {"hidden": [8], "dropout": [0.0], "lr": [0.01]}}]}


def test_expand_grid():
    assert train.expand_grid({"a": [1, 2], "b": ["x"]}) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]
    assert train.expand_grid(None) == [{}]


def test_runner_validation_only_never_scores_test(data, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(train, "test_scores", lambda *a: called.append(1))
    results = train.run(CFG, data, None, False, tmp_path / "out", tmp_path / "tables")
    assert not called and [r["name"] for r in results] == ["src", "lr", "g"]
    assert not (tmp_path / "tables" / "t.md").exists() and (tmp_path / "tables" / "t_validation.md").exists()
    preds = [json.loads(l) for l in (tmp_path / "out" / "t" / "predictions.jsonl").read_text().splitlines()]
    assert {p["split"] for p in preds} == {"validation"}
    runs = [json.loads(l) for l in (tmp_path / "out" / "t" / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == (2 + 2 + 1) * 2 and all("test" not in json.dumps(r["validation"]) for r in runs)
    assert sum(r["selected"] for r in runs) == 3 * 2


def test_runner_selects_on_validation_and_scores_test_once(data, tmp_path):
    results = train.run(CFG, data, ["lr"], True, tmp_path / "out", tmp_path / "tables")
    r = results[0]
    scores = [p["selection_score"] for p in r["points"]]
    assert r["best"] == int(np.argmax(scores))
    summary = json.loads((tmp_path / "tables" / "t.json").read_text())
    assert set(summary["models"]) == {"lr"} and summary["meta"]["test_scored"]
    assert set(summary["models"]["lr"]["test"]) == {"reader", "persona"}
    table = (tmp_path / "tables" / "t.md").read_text()
    assert "persona labels (reference)" in table and "| lr |" in table
    preds = [json.loads(l) for l in (tmp_path / "out" / "t" / "predictions.jsonl").read_text().splitlines()]
    assert {p["split"] for p in preds} == {"validation", "test"}


def test_test_table_has_both_label_sets_and_render_matches(data, tmp_path):
    train.run(CFG, data, ["lr"], True, tmp_path / "out", tmp_path / "tables")
    table = (tmp_path / "tables" / "t.md").read_text()
    assert "## Against the reader's ratings" in table and "## Against the persona labels" in table
    assert table.count("| model | F1 | PR-AUC | precision | recall | κ | seconds per run |") == 2
    assert table.count("| lr |") == 2
    assert train.render_test_table(CFG, data, tmp_path / "out", tmp_path / "tables") == table


def test_persona_reference_uses_hard_labels(data):
    ref = train.persona_reference(data, "more_like_this")
    test = data.masks["test"]
    agree = (data.y[test] == data.reader_y[test]).mean()
    assert math.isclose(ref["accuracy"], agree)


def test_unknown_model_name_fails(data, tmp_path):
    with pytest.raises(ValueError, match="unknown model names"):
        train.run(CFG, data, ["nope"], False, tmp_path, tmp_path)


def test_real_config_loads():
    from pathlib import Path

    cfg = train.load_config(Path("config/models.yml"))
    names = [m["name"] for m in cfg["models"]]
    assert {"source_only", "label_propagation", "mlp", "gcn", "transformer"} <= set(names)
    assert len(cfg["seeds"]) == 5
    for m in cfg["models"]:
        if m["kind"] == "transformer":
            assert all(h % cfg["neural"]["heads"] == 0 for h in m["grid"]["hidden"])


def test_weights_are_optional_and_change_the_fit():
    import dataclasses

    d = synthetic()
    w_equal = dataclasses.replace(d, weight=np.ones(d.n_items))
    rng = np.random.default_rng(1)
    w_uneven = dataclasses.replace(d, weight=rng.choice([1.0, 10.0], size=d.n_items))
    for kind, params in (("source_only", {"alpha": 1.0}), ("logreg", {"features": "emb", "C": 1.0}),
                         ("random_forest", {"features": "emb", "n_estimators": 20}),
                         ("gradient_boosting", {"features": "emb", "learning_rate": 0.1, "min_samples_leaf": 5})):
        base = baselines.BASELINES[kind](d, params, 0)
        if kind != "random_forest":  # sklearn's forest bootstrap treats a weight vector differently from none
            assert np.allclose(baselines.BASELINES[kind](w_equal, params, 0), base, atol=1e-6), kind  # equal weights = none
        assert not np.allclose(baselines.BASELINES[kind](w_uneven, params, 0), base), kind
    nn = {"hidden": 16, "dropout": 0.0, "lr": 0.01, "epochs": 20, "patience": 30}
    a, _ = gnn.fit_predict("gcn", d, nn, 0)
    b, _ = gnn.fit_predict("gcn", w_equal, nn, 0)
    c, _ = gnn.fit_predict("gcn", w_uneven, nn, 0)
    assert np.allclose(a, b, atol=1e-5) and not np.allclose(a, c)
