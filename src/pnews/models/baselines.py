"""Non-graph baselines and label propagation. Each `fit_predict` trains on the train items' persona
labels only and returns a score for every item (higher = more likely more_like_this).
"""

from __future__ import annotations

import numpy as np
import torch

from pnews.models.data import ModelData


def source_only(data: ModelData, params: dict, seed: int) -> np.ndarray:
    """Each source's share of more_like_this among its train items, smoothed toward the overall
    train share with weight `alpha` (pseudo-items); sources without train items get the overall share."""
    train = data.masks["train"]
    prior = float(data.y[train].mean())
    alpha = float(params.get("alpha", 1.0))
    pos, cnt = {}, {}
    for s, yi, m in zip(data.source_ids, data.y, train):
        if m:
            pos[s] = pos.get(s, 0) + int(yi)
            cnt[s] = cnt.get(s, 0) + 1
    rate = {s: (pos[s] + alpha * prior) / (cnt[s] + alpha) for s in cnt}
    return np.array([rate.get(s, prior) for s in data.source_ids], dtype=float)


def _xy(data: ModelData, params: dict):
    x = data.features[params["features"]]
    train = data.masks["train"]
    return x, x[train], data.y[train]


def logreg(data: ModelData, params: dict, seed: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, xt, yt = _xy(data, params)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], class_weight="balanced",
                                                               max_iter=5000, random_state=seed))
    return model.fit(xt, yt).predict_proba(x)[:, 1]


def random_forest(data: ModelData, params: dict, seed: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestClassifier

    x, xt, yt = _xy(data, params)
    model = RandomForestClassifier(n_estimators=params.get("n_estimators", 500),
                                   min_samples_leaf=params.get("min_samples_leaf", 1),
                                   max_features=params.get("max_features", "sqrt"),
                                   class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    return model.fit(xt, yt).predict_proba(x)[:, 1]


def gradient_boosting(data: ModelData, params: dict, seed: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, xt, yt = _xy(data, params)
    model = HistGradientBoostingClassifier(learning_rate=params["learning_rate"], max_iter=params.get("max_iter", 200),
                                           max_leaf_nodes=params.get("max_leaf_nodes", 31),
                                           l2_regularization=params.get("l2_regularization", 0.0),
                                           min_samples_leaf=params.get("min_samples_leaf", 20),
                                           class_weight="balanced", early_stopping=False, random_state=seed)
    return model.fit(xt, yt).predict_proba(x)[:, 1]


def label_propagation(data: ModelData, params: dict, seed: int) -> np.ndarray:
    """Spread the train labels over the `similar` edges (Zhou et al. 2004, as in PyG's
    LabelPropagation): F <- alpha * S F + (1 - alpha) Y, with S the symmetrically normalized
    cosine-weighted adjacency and Y the one-hot train labels (zeros for other items).
    Score = F[:, 1] / (F[:, 0] + F[:, 1]); items no train label reaches get the train share."""
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    from torch_geometric.nn.models import LabelPropagation

    n = data.n_items
    train = torch.from_numpy(data.masks["train"])
    y = torch.from_numpy(data.y).long()
    ei = torch.from_numpy(data.similar_edge_index).long()
    w = torch.from_numpy(data.similar_weight).float() if params.get("weighted", True) else torch.ones(ei.size(1))
    ei, w = gcn_norm(ei, w, num_nodes=n, add_self_loops=False)
    lp = LabelPropagation(num_layers=params["num_layers"], alpha=params["alpha"])
    out = lp(y, ei, mask=train, edge_weight=w, post_step=lambda f: f.clamp(min=0.0))
    total = out.sum(dim=1)
    prior = float(data.y[data.masks["train"]].mean())
    score = torch.where(total > 0, out[:, 1] / total.clamp(min=1e-12), torch.full_like(total, prior))
    return score.numpy().astype(float)


BASELINES = {
    "source_only": source_only,
    "logreg": logreg,
    "random_forest": random_forest,
    "gradient_boosting": gradient_boosting,
    "label_propagation": label_propagation,
}
