# Feed versions (experimental extension)

Never part of results_v1. Each version is one fixed model (saved per seed when the version is created) that scores new items without training. Results per window: the ratings made while that version was the newest, credited to the version (or the random discovery slot) that showed the item.

| version | cutoff | model | reader weight | labels (reader train / validation / persona) | selection |
|---|---|---|---:|---|---|
| v1 | 2026-11-28T05:00 | random_forest_emb_src_topics | — | 0 / 0 / 851 (202) + 224 (62) | author, Dec 5: results_v1's best model on the reader's ratings (test PR-AUC 0.506); trained on persona labels as in results_v1 |
| v2 | 2026-12-09T03:37 | random_forest_emb | 10 | 460 (127) / 114 (33) / 1075 (264) + 0 | best mean validation PR-AUC on the reader's ratings (0.782 ± 0.007) of 20 candidates (models × reader weights, each at its best grid point) |

Counts in brackets: more_like_this.

| window | shown by | shown | rated | liked | liked / shown | liked / rated | show less |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | v1 | 359 | 189 | 56 | 16% | 30% | 61 |
| v1 | random | 52 | 21 | 4 | 8% | 19% | 8 |
| v2 | v1 | 38 | 29 | 10 | 26% | 34% | 4 |
| v2 | v2 | 38 | 30 | 20 | 53% | 67% | 0 |
| v2 | random | 9 | 6 | 1 | 11% | 17% | 4 |

Interleaving: in a window with two live versions, the newest wins if more of the liked items are its picks (team draft gives both versions the same number of places at every depth of the feed). Sign test: two-sided, the chance of a split at least this uneven if a liked item were equally likely to be either version's pick. All ratings come from one reader, so p is indicative.

| window | newest vs. previous | shown | liked | winner | sign test p |
|---|---|---:|---:|---|---:|
| v2 | v2 vs. v1 | 38 / 38 | 20 / 10 | v2 | 0.099 |
