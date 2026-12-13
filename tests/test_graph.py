"""Tests for pnews.graph on a small hand-made dataset."""

import torch

from pnews import graph

FEEDS = [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}, {"id": "gone", "name": "Unused"}]
ITEMS = [
    {"item_id": "i2", "source_id": "a", "title": "Two", "published_at": "2026-02-01T00:00:00+00:00"},
    {"item_id": "i1", "source_id": "a", "title": "One", "published_at": "2026-01-01T00:00:00+00:00"},
    {"item_id": "i3", "source_id": "b", "title": "Three", "published_at": "2026-03-01T00:00:00+00:00"},
    {"item_id": "i4", "source_id": "b", "title": "Not enriched", "published_at": "2026-03-02T00:00:00+00:00"},
    {"item_id": "i5", "source_id": "removed", "title": "Old feed", "published_at": "2026-03-03T00:00:00+00:00"},
]


def ent(eid, etype="organization"):
    return {"entity_id": eid, "name": eid.split(":")[1].title(), "type": etype, "mention": "x"}


ROWS = [
    {"item_id": "i1", "entities": [ent("organization:openai"), ent("person:ann", "person")]},
    {"item_id": "i2", "entities": [ent("organization:openai")]},
    {"item_id": "i3", "entities": [ent("organization:openai"), ent("location:us", "location")]},
    {"item_id": "i5", "entities": [ent("organization:openai")]},
]


def test_build_graph_nodes_edges_and_order():
    data, nodes = graph.build_graph(ITEMS, ROWS, FEEDS)
    assert [i["id"] for i in nodes["item"]] == ["i1", "i2", "i3"]  # enriched, configured, time-ordered
    assert data["item"].num_nodes == 3 and data["source"].num_nodes == 3
    assert [e["id"] for e in nodes["entity"]] == ["location:us", "organization:openai", "person:ann"]
    assert data[graph.FROM].edge_index.tolist() == [[0, 1, 2], [0, 0, 1]]
    assert data[graph.MENTIONS].edge_index.size(1) == 5
    assert data["entity"].x.tolist()[1] == [1.0, 0.0, 0.0, 0.0]  # organization one-hot
    assert data["item"].published_ts[0] < data["item"].published_ts[2]


def test_min_entity_items_drops_single_item_entities():
    data, nodes = graph.build_graph(ITEMS, ROWS, FEEDS, min_entity_items=2)
    assert [e["id"] for e in nodes["entity"]] == ["organization:openai"]
    assert data[graph.MENTIONS].edge_index.size(1) == 3


def test_stats():
    data, nodes = graph.build_graph(ITEMS, ROWS, FEEDS)
    s = graph.compute_stats(data, nodes)
    assert s["nodes"] == {"item": 3, "source": 3, "entity": 3, "total": 9}
    assert s["edges"]["from"] == 3 and s["edges"]["mentions"] == 5
    assert s["entity_degree"]["singletons"] == 2 and s["entity_degree"]["multi_source"] == 1
    assert s["item_links_via_entities"]["item_pairs"] == 3  # all three share OpenAI
    assert s["item_links_via_entities"]["cross_source_pairs"] == 2
    assert s["full_graph"]["connected_components"] == 2  # the unused source node is isolated
    assert s["top_entities"][0] == {"name": "Openai", "type": "organization", "items": 3, "sources": 2}


def test_reverse_edges_added_for_saving():
    from torch_geometric.transforms import ToUndirected

    data, _ = graph.build_graph(ITEMS, ROWS, FEEDS)
    und = ToUndirected()(data)
    assert ("entity", "rev_mentions", "item") in und.edge_types
    assert torch.equal(und["entity", "rev_mentions", "item"].edge_index, data[graph.MENTIONS].edge_index.flip(0))


def test_build_is_deterministic():
    d1, n1 = graph.build_graph(ITEMS, ROWS, FEEDS)
    d2, n2 = graph.build_graph(list(reversed(ITEMS)), list(reversed(ROWS)), FEEDS)
    assert n1 == n2 and torch.equal(d1[graph.MENTIONS].edge_index, d2[graph.MENTIONS].edge_index)


def test_gexf_export_round_trip(tmp_path):
    import networkx as nx

    data, nodes = graph.build_graph(ITEMS, ROWS, FEEDS)
    path = tmp_path / "g.gexf"
    graph.export_gexf(data, nodes, path, seed=1)
    g = nx.read_gexf(path)
    assert g.number_of_nodes() == 9 and g.number_of_edges() == 8  # 3 from + 5 mentions
    assert g.nodes["entity:organization:openai"]["label"] == "Openai"
    assert g.nodes["entity:organization:openai"]["node_type"] == "entity"
    assert g.nodes["entity:organization:openai"]["degree"] == 3
    assert g.nodes["item:i1"]["source_id"] == "a"
    assert {d["relation"] for _, _, d in g.edges(data=True)} == {"from", "mentions"}


# ---------------------------------------------------------------- v1: split, topics, embeddings, similar

import numpy as np  # noqa: E402

TOPICS = [{"id": "ai", "desc": "x"}, {"id": "science", "desc": "y"}]
TOPIC_ROWS = [
    {"item_id": "i1", "topics": ["science", "ai"], "probs": {"ai": 0.9, "science": 0.6}},
    {"item_id": "i2", "topics": ["ai"], "probs": {"ai": 0.8, "science": 0.1}},
    {"item_id": "i3", "topics": ["science"], "probs": {"ai": 0.2, "science": 0.7}},
]
SPLIT = {"i1": "train", "i2": "validation", "i3": "test"}
# i1 and i2 point the same way; i3 is orthogonal to both.
EMB = (np.array([[1.0, 0.0], [0.0, 1.0], [0.96, 0.28]], dtype=np.float32), {"i1": 0, "i3": 1, "i2": 2})


def build_v1(**kw):
    args = dict(split=SPLIT, topic_rows=TOPIC_ROWS, topic_list=TOPICS, embeddings=EMB, similar={"k": 1})
    args.update(kw)
    return graph.build_graph(ITEMS, ROWS, FEEDS, 1, **args)


def test_v1_split_items_masks_and_features():
    data, nodes = build_v1()
    assert [i["id"] for i in nodes["item"]] == ["i1", "i2", "i3"] and nodes["item"][2]["split"] == "test"
    assert data["item"].train_mask.tolist() == [True, False, False]
    assert data["item"].val_mask.tolist() == [False, True, False]
    assert data["item"].test_mask.tolist() == [False, False, True]
    assert data["item"].x.tolist()[1] == [np.float32(0.96).item(), np.float32(0.28).item()]  # i2's row, by item_id
    assert not any(k in data["item"] for k in ("y", "label"))  # no labels in the graph


def test_v1_about_edges_weighted_by_probability():
    data, nodes = build_v1()
    assert [t["id"] for t in nodes["topic"]] == ["ai", "science"]
    assert data[graph.ABOUT].edge_index.tolist() == [[0, 0, 1, 2], [0, 1, 0, 1]]
    assert data[graph.ABOUT].edge_weight.tolist() == [np.float32(x).item() for x in (0.9, 0.6, 0.8, 0.7)]
    assert data["topic"].x.shape == (2, 2)


def test_knn_pairs_union_threshold_and_ties():
    x = np.array([[1, 0], [1, 0], [0, 1], [0.8, 0.6]], dtype=np.float32)
    # k=1: 0<->1 (cos 1); 3 -> 0 (0.8, tie with 1 goes to the lower index); 2 -> 3 (0.6)
    assert graph.knn_pairs(x, 1) == [(0, 1, 1.0), (0, 3, 0.8), (2, 3, 0.6)]
    assert graph.knn_pairs(x, 1, min_cosine=0.7) == [(0, 1, 1.0), (0, 3, 0.8)]
    assert graph.knn_pairs(x[:1], 3) == []


def test_v1_similar_edges_and_isolation_stats():
    data, nodes = build_v1()
    # i1-i2 cosine 0.96; i3's nearest is i2 (0.28) -> 2 undirected pairs with k=1
    assert data[graph.SIMILAR].edge_index.tolist() == [[0, 1], [1, 2]]
    s = graph.compute_stats(data, nodes)
    assert s["edges"]["about"] == 4 and s["edges"]["similar"] == 2 and s["nodes"]["topic"] == 2
    assert s["isolated_items"]["similar"] == 0 and s["isolated_items"]["any edge type"] == 0
    assert s["split"] == {"train": 1, "validation": 1, "test": 1}
    data, nodes = build_v1(similar={"k": 1, "min_cosine": 0.5})
    s = graph.compute_stats(data, nodes)
    assert s["edges"]["similar"] == 1 and s["isolated_items"]["similar"] == 1
    assert "| similar | 1 | 33.3% |" in graph.stats_markdown(s, "t")


def test_v1_hub_entities_dropped_by_share():
    data, nodes = build_v1(max_entity_share=0.5)  # openai is in 3 of 3 items
    assert "organization:openai" not in {e["id"] for e in nodes["entity"]}
    assert nodes["dropped_hub_entities"][0]["id"] == "organization:openai"


def test_v1_missing_inputs_fail_loudly():
    import pytest

    with pytest.raises(ValueError, match="no embedding"):
        build_v1(embeddings=(EMB[0], {"i1": 0}))
    with pytest.raises(ValueError, match="no topic row"):
        build_v1(topic_rows=TOPIC_ROWS[:2])
    with pytest.raises(ValueError, match="split items"):
        build_v1(split={**SPLIT, "i4": "test"})  # i4 has no enrichment row
    with pytest.raises(ValueError, match="need embeddings"):
        build_v1(embeddings=None)


def test_v1_undirected_save_and_gexf(tmp_path):
    import networkx as nx
    from torch_geometric.transforms import ToUndirected

    data, nodes = build_v1()
    und = ToUndirected()(data)
    assert ("topic", "rev_about", "item") in und.edge_types
    assert und[graph.SIMILAR].edge_index.size(1) == 4  # both directions
    assert und[graph.SIMILAR].edge_weight.numel() == 4
    path = tmp_path / "g.gexf"
    graph.export_gexf(data, nodes, path, seed=1)
    g = nx.read_gexf(path)
    assert {d["relation"] for _, _, d in g.edges(data=True)} == {"from", "mentions", "about", "similar"}
    assert g.nodes["item:i3"]["split"] == "test" and g.nodes["topic:ai"]["node_type"] == "topic"


def test_v1_figures(tmp_path):
    data, nodes = build_v1()
    graph.plot_network(data, nodes, tmp_path / "n.png", seed=1, version="t")
    assert (tmp_path / "n.png").stat().st_size > 0


def test_degree_bins_widen_and_end_at_the_largest_degree():
    assert graph.degree_bins({2: 5, 3: 1, 7: 2, 12: 1, 398: 1}) == [
        ("2", 5), ("3", 1), ("4", 0), ("5–9", 2), ("10–19", 1), ("20–49", 0), ("50–99", 0), ("100–199", 0), ("200–398", 1)]
    assert graph.degree_bins({1: 3, 10: 1}) == [("1", 3), ("2", 0), ("3", 0), ("4", 0), ("5–9", 0), ("10", 1)]
    assert graph.degree_bins({}) == []

