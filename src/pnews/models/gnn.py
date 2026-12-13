"""MLP control, GCN and TransformerConv on one graph of all node types (data.to_torch_graph).

All three share the input layers (one linear layer per node type, mapping item embeddings and
the source / entity-type / topic one-hots to `hidden`), the depth, the output layer and the
training loop, so they differ only in how a layer mixes information:
    mlp          a linear layer per node, no message passing (the control)
    gcn          GCNConv: degree-normalized mean over neighbours, edge types ignored
    transformer  TransformerConv: attention over neighbours, with a learned embedding of the
                 edge type (e.g. item-mentions-entity, topic-rev_about-item) in keys and values
Training: full batch, binary cross-entropy on the train items (persona labels) with the
positive class weighted by negatives/positives (weighted counts and per-item loss weights when
`data.weight` is set: feed app only), Adam, early stopping on validation PR-AUC
(persona labels); the best epoch's weights are kept.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import GCNConv, TransformerConv

from pnews.models.data import ModelData, to_torch_graph

KINDS = ("mlp", "gcn", "transformer")


class ItemClassifier(nn.Module):
    def __init__(self, kind: str, in_dims: dict[str, int], hidden: int, num_layers: int, dropout: float,
                 num_edge_types: int = 0, heads: int = 4, edge_dim: int = 16, attn_dropout: float = 0.1):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if kind == "transformer" and hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.kind, self.dropout = kind, dropout
        self.encoders = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dims.items()})
        layers = []
        for _ in range(num_layers):
            if kind == "mlp":
                layers.append(nn.Linear(hidden, hidden))
            elif kind == "gcn":
                layers.append(GCNConv(hidden, hidden))
            else:
                layers.append(TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim,
                                              dropout=attn_dropout, root_weight=True))
        self.layers = nn.ModuleList(layers)
        self.edge_emb = nn.Embedding(max(num_edge_types, 1), edge_dim) if kind == "transformer" else None
        self.head = nn.Linear(hidden, 1)

    def forward(self, g: dict, return_attention: bool = False):
        h = torch.cat([self.encoders[t](g["xs"][t]) for t in g["order"]])
        h = F.dropout(F.relu(h), self.dropout, self.training)
        attention = []
        edge_attr = self.edge_emb(g["edge_type"]) if self.edge_emb is not None else None
        for layer in self.layers:
            if self.kind == "mlp":
                h = layer(h)
            elif self.kind == "gcn":
                h = layer(h, g["edge_index"])
            elif return_attention:
                h, (ei, alpha) = layer(h, g["edge_index"], edge_attr=edge_attr, return_attention_weights=True)
                attention.append((ei, alpha))
            else:
                h = layer(h, g["edge_index"], edge_attr=edge_attr)
            h = F.dropout(F.relu(h), self.dropout, self.training)
        logits = self.head(h[: g["n_items"]]).squeeze(-1)
        return (logits, attention) if return_attention else logits


def build_model(kind: str, g: dict, params: dict) -> ItemClassifier:
    return ItemClassifier(kind, {t: x.size(1) for t, x in g["xs"].items()}, params["hidden"], params.get("layers", 2),
                          params["dropout"], num_edge_types=len(g["edge_type_names"]), heads=params.get("heads", 4),
                          edge_dim=params.get("edge_dim", 16), attn_dropout=params.get("attn_dropout", 0.1))


def fit_predict(kind: str, data: ModelData, params: dict, seed: int, return_model: bool = False):
    """Train on the train items, stop early on validation PR-AUC, return scores for every item
    (and the trained model and graph if return_model)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = to_torch_graph(data.hetero, params.get("drop_relations"))
    model = build_model(kind, g, params)
    train = torch.from_numpy(data.masks["train"])
    val = data.masks["validation"]
    y = torch.from_numpy(data.y).float()
    w = torch.from_numpy(data.weight).float() if data.weight is not None else None
    if w is None:
        n_pos = float(y[train].sum())
        pos_weight = torch.tensor((float(train.sum()) - n_pos) / max(n_pos, 1.0))
    else:
        n_pos = float((w * y)[train].sum())
        pos_weight = torch.tensor((float(w[train].sum()) - n_pos) / max(n_pos, 1e-12))
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params.get("weight_decay", 5e-4))

    best, best_state, best_epoch, waited = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, params.get("epochs", 300) + 1):
        model.train()
        opt.zero_grad()
        logits = model(g)
        loss = F.binary_cross_entropy_with_logits(logits[train], y[train], pos_weight=pos_weight,
                                                  weight=None if w is None else w[train] / w[train].mean())
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(g)).numpy()
        ap = average_precision_score(data.y[val], scores[val]) if data.y[val].any() else 0.0
        if ap > best:
            best, best_state, best_epoch, waited = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= params.get("patience", 30):
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(g)).numpy().astype(float)
    info = {"epochs": epoch, "best_epoch": best_epoch, "seconds": round(time.time() - t0, 2)}
    return (scores, info, model, g) if return_model else (scores, info)
