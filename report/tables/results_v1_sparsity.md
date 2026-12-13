# results_v1: connected vs. isolated test items

Read from the saved test predictions (selected grid point, 5 seeds); nothing retrained. Shift = how far each graph model's prediction moves from the MLP (same network, no message passing): mean |score difference| (scores averaged over seeds), mean |percentile-rank difference| among all test items, and the share of decisions that differ (seeds paired). Every item keeps its source and topics, so isolated items still get messages through those.

| group | items | reader + | persona + | gcn score shift | gcn rank shift | gcn flips | transformer score shift | transformer rank shift | transformer flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| isolated: share no entity with another item | 14 | 1 | 4 | 0.142 | 0.145 | 12.9% | 0.115 | 0.095 | 18.6% |
| connected (entities) | 350 | 99 | 97 | 0.131 | 0.112 | 14.3% | 0.092 | 0.112 | 14.8% |
| isolated: have no `similar` edge | 14 | 2 | 2 | 0.170 | 0.173 | 11.4% | 0.122 | 0.176 | 12.9% |
| connected (similar) | 350 | 98 | 99 | 0.130 | 0.111 | 14.4% | 0.092 | 0.109 | 15.0% |

Accuracy against the reader (mean over seeds). Footnote only: the isolated groups are 14 items with 1–2 reader positives, so an all-negative predictor already scores 86–93%.

| group | mlp | gcn | transformer |
|---|---:|---:|---:|
| entities isolated | 77.1% | 81.4% | 78.6% |
| entities connected | 69.1% | 68.1% | 66.0% |
| similar isolated | 85.7% | 77.1% | 78.6% |
| similar connected | 68.8% | 68.2% | 66.0% |
