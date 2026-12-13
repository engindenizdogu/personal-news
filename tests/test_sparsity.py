"""Tests for the connected vs. isolated comparison (pnews.sparsity), on hand-made inputs."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from pnews import sparsity


def fake_data():
    """6 items, all test. Entity 0 shared by items 0-1, entity 1 only in item 2 (item 3-5: entity 2
    shared by 3-4, item 5 none). Similar edges 0-1 and 3-4 (both directions)."""
    h = HeteroData()
    h["item", "mentions", "entity"].edge_index = torch.tensor([[0, 1, 2, 3, 4], [0, 0, 1, 2, 2]])
    return SimpleNamespace(hetero=h, n_items=6, similar_edge_index=np.array([[0, 1, 3, 4], [1, 0, 4, 3]]),
                           masks={"test": np.ones(6, bool)}, reader_y=np.array([1, 0, 0, 1, 0, 0]),
                           y=np.array([1, 1, 0, 0, 0, 0]))


def runs(scores, preds, seeds=(1, 2)):
    return {s: (np.array(scores, float), np.array(preds)) for s in seeds}


def test_isolated_masks():
    iso = sparsity.isolated_masks(fake_data())
    assert iso["entities"].tolist() == [False, False, True, False, False, True]
    assert iso["similar"].tolist() == [False, False, True, False, False, True]


def test_graph_effect_zero_for_identical_and_counts_flips():
    test = np.ones(4, bool)
    ref = runs([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1])
    same = sparsity.graph_effect(ref, ref, test, test)
    assert same["score_shift"] == same["rank_shift"] == same["flips"] == 0.0
    # reversed order: ranks 0, 1/3, 2/3, 1 become 1, 2/3, 1/3, 0; decisions all flipped
    rev = runs([0.4, 0.3, 0.2, 0.1], [1, 1, 0, 0])
    eff = sparsity.graph_effect(rev, ref, test, test)
    assert math.isclose(eff["score_shift"], 0.2) and math.isclose(eff["rank_shift"], (1 + 1 / 3 + 1 / 3 + 1) / 4)
    assert eff["flips"] == 1.0 and eff["seeds"] == 2
    part = sparsity.graph_effect(rev, ref, test, np.array([True, False, False, False]))
    assert math.isclose(part["score_shift"], 0.3) and part["rank_shift"] == 1.0


def test_build_groups_counts_and_accuracy():
    d = fake_data()
    preds = {"mlp": runs([0.9, 0.2, 0.1, 0.8, 0.3, 0.2], [1, 0, 0, 1, 0, 0]),
             "gcn": runs([0.9, 0.2, 0.6, 0.8, 0.3, 0.2], [1, 0, 1, 1, 0, 0])}
    res = sparsity.build(d, preds, ["gcn"], "mlp")
    iso, con = res["groups"]["entities:isolated"], res["groups"]["entities:connected"]
    assert (iso["n"], iso["reader_positives"], con["n"], con["reader_positives"]) == (2, 0, 4, 2)
    assert iso["shift"]["gcn"]["flips"] == 0.5 and con["shift"]["gcn"]["flips"] == 0.0  # item 2 flips
    assert iso["accuracy"] == {"mlp": 1.0, "gcn": 0.5} and con["accuracy"]["gcn"] == 1.0
    md = sparsity.markdown(res, "vtest")
    assert "isolated: share no entity with another item | 2 | 0 | 0 |" in md


def test_missing_predictions_fail():
    with pytest.raises(ValueError, match="no test predictions"):
        sparsity.build(fake_data(), {"mlp": runs([0] * 6, [0] * 6)}, ["gcn"], "mlp")
