# v2: candidates

Cutoff 2026-12-09T03:37:26+00:00. Validation: the reader's 114 most recent ratings per source (33 more_like_this). Selected: **random_forest_emb**, reader weight 10.

| model | reader weight | selected grid point | validation PR-AUC | validation F1 | seconds per run |
|---|---:|---|---:|---:|---:|
| source_only | 3 | alpha=1.0 | 0.548 ± 0.000 | 0.597 ± 0.000 | 0.0 |
| logreg_emb | 3 | C=0.001 | 0.731 ± 0.000 | 0.655 ± 0.000 | 0.2 |
| logreg_emb_src_topics | 3 | C=0.001 | 0.718 ± 0.000 | 0.641 ± 0.000 | 0.0 |
| random_forest_emb | 3 | min_samples_leaf=5, max_features=0.1 | 0.745 ± 0.004 | 0.668 ± 0.015 | 1.5 |
| random_forest_emb_src_topics | 3 | min_samples_leaf=5, max_features=sqrt | 0.740 ± 0.008 | 0.672 ± 0.013 | 0.8 |
| gradient_boosting_emb | 3 | learning_rate=0.03, max_leaf_nodes=7 | 0.720 ± 0.000 | 0.644 ± 0.000 | 25.0 |
| gradient_boosting_emb_src_topics | 3 | learning_rate=0.03, max_leaf_nodes=7 | 0.693 ± 0.000 | 0.622 ± 0.000 | 24.2 |
| mlp | 3 | hidden=64, dropout=0.5, lr=0.003 | 0.759 ± 0.013 | 0.684 ± 0.017 | 0.4 |
| gcn | 3 | hidden=64, dropout=0.3, lr=0.003 | 0.736 ± 0.014 | 0.688 ± 0.021 | 2.0 |
| transformer | 3 | hidden=64, dropout=0.5, lr=0.01 | 0.710 ± 0.009 | 0.652 ± 0.016 | 2.8 |
| source_only | 10 | alpha=1.0 | 0.558 ± 0.000 | 0.620 ± 0.000 | 0.0 |
| logreg_emb | 10 | C=0.001 | 0.685 ± 0.000 | 0.687 ± 0.000 | 0.0 |
| logreg_emb_src_topics | 10 | C=0.001 | 0.681 ± 0.000 | 0.693 ± 0.000 | 0.0 |
| random_forest_emb | 10 | min_samples_leaf=5, max_features=0.1 | 0.782 ± 0.007 | 0.734 ± 0.011 | 1.5 |
| random_forest_emb_src_topics | 10 | min_samples_leaf=5, max_features=0.1 | 0.774 ± 0.003 | 0.727 ± 0.011 | 1.5 |
| gradient_boosting_emb | 10 | learning_rate=0.03, max_leaf_nodes=7 | 0.747 ± 0.000 | 0.641 ± 0.000 | 26.4 |
| gradient_boosting_emb_src_topics | 10 | learning_rate=0.03, max_leaf_nodes=7 | 0.738 ± 0.000 | 0.647 ± 0.000 | 48.0 |
| mlp | 10 | hidden=64, dropout=0.5, lr=0.01 | 0.751 ± 0.025 | 0.719 ± 0.015 | 0.5 |
| gcn | 10 | hidden=64, dropout=0.3, lr=0.003 | 0.749 ± 0.014 | 0.703 ± 0.024 | 3.4 |
| transformer | 10 | hidden=32, dropout=0.3, lr=0.003 | 0.718 ± 0.022 | 0.690 ± 0.012 | 2.8 |
