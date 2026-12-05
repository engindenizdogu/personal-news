# results_v1: test results

Test items: 364 (18 items on the exclusion list left out of the graph). Mean ± std over 5 seeds; selected grid point and threshold from validation only. The same predictions are scored twice: against the reader's ratings (main result) and against the persona labels the models were trained on (secondary).

## Against the reader's ratings (100 more_like_this)

| model | F1 | PR-AUC | precision | recall | κ | seconds per run |
|---|---:|---:|---:|---:|---:|---:|
| *persona labels (reference)* | 0.488 | 0.604 | 0.485 | 0.490 | 0.292 | — |
| source_only | 0.462 ± 0.000 | 0.446 ± 0.000 | 0.465 ± 0.000 | 0.460 ± 0.000 | 0.260 ± 0.000 | 0.0 |
| logreg_emb | 0.434 ± 0.000 | 0.472 ± 0.000 | 0.411 ± 0.000 | 0.460 ± 0.000 | 0.202 ± 0.000 | 0.0 |
| logreg_emb_src_topics | 0.425 ± 0.000 | 0.454 ± 0.000 | 0.441 ± 0.000 | 0.410 ± 0.000 | 0.218 ± 0.000 | 0.0 |
| random_forest_emb | 0.485 ± 0.010 | 0.496 ± 0.006 | 0.469 ± 0.021 | 0.504 ± 0.030 | 0.280 ± 0.017 | 0.8 |
| random_forest_emb_src_topics | 0.490 ± 0.011 | 0.506 ± 0.003 | 0.478 ± 0.016 | 0.504 ± 0.029 | 0.290 ± 0.013 | 1.0 |
| gradient_boosting_emb | 0.447 ± 0.000 | 0.474 ± 0.000 | 0.477 ± 0.000 | 0.420 ± 0.000 | 0.255 ± 0.000 | 23.4 |
| gradient_boosting_emb_src_topics | 0.473 ± 0.000 | 0.494 ± 0.000 | 0.458 ± 0.000 | 0.490 ± 0.000 | 0.265 ± 0.000 | 25.1 |
| label_propagation | 0.472 ± 0.000 | 0.420 ± 0.000 | 0.484 ± 0.000 | 0.460 ± 0.000 | 0.279 ± 0.000 | 0.0 |
| mlp | 0.376 ± 0.032 | 0.434 ± 0.005 | 0.436 ± 0.033 | 0.340 ± 0.071 | 0.180 ± 0.014 | 0.4 |
| gcn | 0.451 ± 0.013 | 0.485 ± 0.004 | 0.439 ± 0.037 | 0.472 ± 0.055 | 0.233 ± 0.021 | 3.6 |
| transformer | 0.427 ± 0.040 | 0.419 ± 0.017 | 0.405 ± 0.018 | 0.460 ± 0.082 | 0.193 ± 0.029 | 4.5 |

## Against the persona labels (101 more_like_this)

How well each model imitates the labeller it was trained on. No reference row: the persona labels score 1 against themselves.

| model | F1 | PR-AUC | precision | recall | κ | seconds per run |
|---|---:|---:|---:|---:|---:|---:|
| source_only | 0.610 ± 0.000 | 0.590 ± 0.000 | 0.616 ± 0.000 | 0.604 ± 0.000 | 0.462 ± 0.000 | 0.0 |
| logreg_emb | 0.714 ± 0.000 | 0.791 ± 0.000 | 0.679 ± 0.000 | 0.752 ± 0.000 | 0.596 ± 0.000 | 0.0 |
| logreg_emb_src_topics | 0.722 ± 0.000 | 0.820 ± 0.000 | 0.753 ± 0.000 | 0.693 ± 0.000 | 0.621 ± 0.000 | 0.0 |
| random_forest_emb | 0.667 ± 0.005 | 0.751 ± 0.008 | 0.648 ± 0.034 | 0.689 ± 0.035 | 0.533 ± 0.014 | 0.8 |
| random_forest_emb_src_topics | 0.691 ± 0.010 | 0.779 ± 0.002 | 0.678 ± 0.026 | 0.707 ± 0.035 | 0.569 ± 0.013 | 1.0 |
| gradient_boosting_emb | 0.667 ± 0.000 | 0.779 ± 0.000 | 0.716 ± 0.000 | 0.624 ± 0.000 | 0.551 ± 0.000 | 23.4 |
| gradient_boosting_emb_src_topics | 0.731 ± 0.000 | 0.802 ± 0.000 | 0.710 ± 0.000 | 0.752 ± 0.000 | 0.623 ± 0.000 | 25.1 |
| label_propagation | 0.724 ± 0.000 | 0.726 ± 0.000 | 0.747 ± 0.000 | 0.703 ± 0.000 | 0.623 ± 0.000 | 0.0 |
| mlp | 0.646 ± 0.047 | 0.785 ± 0.005 | 0.753 ± 0.060 | 0.580 ± 0.112 | 0.536 ± 0.040 | 0.4 |
| gcn | 0.717 ± 0.010 | 0.822 ± 0.009 | 0.703 ± 0.080 | 0.745 ± 0.065 | 0.604 ± 0.027 | 3.6 |
| transformer | 0.724 ± 0.029 | 0.808 ± 0.015 | 0.692 ± 0.056 | 0.772 ± 0.101 | 0.610 ± 0.027 | 4.5 |
