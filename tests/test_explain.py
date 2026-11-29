"""Tests for the TransformerConv attention explanations (pnews.explain)."""

import json
import math

import numpy as np
import pytest

from pnews import explain
from pnews.models import gnn
from test_models import synthetic

TYPES = ["item-from-source", "source-rev_from-item", "entity-rev_mentions-item", "item-similar-item"]


def layer(dst, typ, w, src=None):
    return {"dst": np.array(dst), "type": np.array(typ), "w": np.array(w, float),
            "src": np.array(src if src is not None else range(len(dst)))}


def test_type_shares_attention_vs_edge_share():
    # item 0: source 0.6, entity 0.2 + 0.2; item 1: similar 1.0
    lay = layer([0, 0, 0, 1], [1, 2, 2, 3], [0.6, 0.2, 0.2, 1.0])
    att, edges = explain.type_shares(lay, np.array([0]), TYPES)
    assert math.isclose(att["source"], 0.6) and math.isclose(att["entity"], 0.4) and att["similar item"] == 0.0
    assert math.isclose(edges["source"], 1 / 3) and math.isclose(edges["entity"], 2 / 3)
    att2, _ = explain.type_shares(lay, np.array([0, 1]), TYPES)
    assert math.isclose(att2["similar item"], 0.5) and math.isclose(att2["source"], 0.3)


def test_choose_items_rules():
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.95, 0.6, 0.5])
    reader = np.array([1, 1, 1, 1, 0, 0, -1])
    test = np.array([True] * 6 + [False])
    isolated = np.array([True, False, False, False, False, True, True])
    picks = explain.choose_items(scores, 0.5, reader, test, isolated)
    assert picks == [("hit", 0), ("hit", 1), ("miss", 3), ("false alarm", 4), ("isolated", 5)]


def test_explain_item_orders_by_weight():
    names = [("item", "A"), ("source", "S"), ("entity", "E"), ("item", "B")]
    lay = layer([0, 0, 0], [1, 2, 3], [0.2, 0.5, 0.3], src=[1, 2, 3])
    top = explain.explain_item(0, lay, names, TYPES, top=2)
    assert [(t["name"], t["type"]) for t in top] == [("E", "entity"), ("B", "similar item")]
    assert math.isclose(top[0]["uniform"], 1 / 3)


PARAMS = {"hidden": 16, "dropout": 0.3, "lr": 0.01, "layers": 2, "epochs": 30, "patience": 10, "heads": 4, "edge_dim": 8}


def test_run_refits_matches_saved_and_attention_sums_to_one():
    data = synthetic()
    saved = {626: gnn.fit_predict("transformer", data, PARAMS, 626)[0]}
    res = explain.run(data, PARAMS, {626: 0.5}, saved, [626], top=3)
    assert res["checks"][0]["max_score_diff"] <= explain.TOLERANCE
    for s in res["summary"]:
        assert math.isclose(sum(v for v, _ in s["attention"].values()), 1.0, rel_tol=1e-5)
        assert math.isclose(sum(s["edge_share"].values()), 1.0, rel_tol=1e-9)
    assert res["examples"] and all(len(ex["top"]) <= 3 for ex in res["examples"])
    assert "TransformerConv attention" in explain.markdown(res, "vtest")
    json.dumps(res)  # serializable


def test_run_stops_when_refit_differs():
    data = synthetic()
    wrong = {626: np.full(data.n_items, 0.5)}
    with pytest.raises(ValueError, match="differ from the saved predictions"):
        explain.run(data, PARAMS, {626: 0.5}, wrong, [626])
