# results_v1: validation (model selection)

Graph v1: 1439 items (train 851, validation 224, test 364). Labels: persona, positive = more_like_this (23.7% of train, 27.7% of validation). Seeds: 5. Grid point chosen by mean validation pr_auc; threshold per run tuned on validation for F1.

| model | grid points | selected | validation PR-AUC | validation F1 | seconds per run |
|---|---:|---|---:|---:|---:|
| source_only | 2 | alpha=1.0 | 0.798 ± 0.000 | 0.764 ± 0.000 | 0.0 |
| logreg_emb | 4 | C=0.1 | 0.888 ± 0.000 | 0.803 ± 0.000 | 0.0 |
| logreg_emb_src_topics | 4 | C=1.0 | 0.913 ± 0.000 | 0.839 ± 0.000 | 0.0 |
| random_forest_emb | 4 | min_samples_leaf=5, max_features=0.1 | 0.816 ± 0.004 | 0.726 ± 0.010 | 0.8 |
| random_forest_emb_src_topics | 4 | min_samples_leaf=1, max_features=0.1 | 0.827 ± 0.005 | 0.733 ± 0.014 | 1.0 |
| gradient_boosting_emb | 4 | learning_rate=0.1, max_leaf_nodes=31 | 0.835 ± 0.000 | 0.763 ± 0.000 | 23.4 |
| gradient_boosting_emb_src_topics | 4 | learning_rate=0.1, max_leaf_nodes=31 | 0.852 ± 0.000 | 0.774 ± 0.000 | 25.1 |
| label_propagation | 8 | alpha=0.7, num_layers=50 | 0.817 ± 0.000 | 0.724 ± 0.000 | 0.0 |
| mlp | 8 | hidden=64, dropout=0.3, lr=0.003 | 0.899 ± 0.006 | 0.811 ± 0.006 | 0.4 |
| gcn | 8 | hidden=64, dropout=0.3, lr=0.003 | 0.882 ± 0.004 | 0.788 ± 0.012 | 3.6 |
| transformer | 8 | hidden=64, dropout=0.5, lr=0.01 | 0.923 ± 0.005 | 0.834 ± 0.006 | 4.5 |
