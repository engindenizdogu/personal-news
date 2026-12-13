# Graph v1: structure and tests

From `notebooks/graph_stats.ipynb`, on graph v1 as `pnews.graph` builds it (no labels or ratings).

## Size and reach

Density per relation: edges ÷ possible pairs of those node types (the density over all node pairs mixes node types that are never linked).

| relation | edges | possible pairs | density |
|---|---:|---:|---:|
| item → source (from) | 1439 | 53243 | 0.0270 |
| item → entity (mentions) | 13351 | 3609012 | 0.0037 |
| item → topic (about) | 2644 | 41731 | 0.0634 |
| item — item (similar) | 4862 | 1034641 | 0.0047 |

1 connected component(s); the largest has 4013 of 4013 nodes. Diameter 7, average shortest path 3.76 (item → entity, topic or source → item is 2 steps; a `similar` edge is 1). Degree assortativity -0.073.

## Degrees

| degree | mean | median | max | skew |
|---|---:|---:|---:|---:|
| entities per item | 9.28 | 7 | 49 | 1.45 |
| topics per item | 1.84 | 2 | 3 | 0.31 |
| similar items per item | 6.76 | 6 | 39 | 2.29 |
| items per entity | 5.32 | 3 | 398 | 16.29 |
| items per topic | 91.17 | 76 | 234 | 1.03 |
| items per source | 38.89 | 20 | 150 | 1.92 |

## Item–item links per relation

Two items are linked through a relation if they share an entity, share a topic or have a `similar` edge (or share a source, for comparison).

| relation | item pairs linked | share of all pairs | within the same source | across sources | isolated items | linked items per item (median) |
|---|---:|---:|---:|---:|---:|---:|
| source | 54919 | 5.3% | 54919 | 0 | 0 | 51 |
| entities | 164047 | 15.9% | 30587 | 133460 | 59 | 163 |
| topics | 146213 | 14.1% | 29649 | 116564 | 0 | 176 |
| similar | 4862 | 0.5% | 2668 | 2194 | 50 | 6 |
| entities, topics or similar | 268892 | 26.0% | 42689 | 226203 | 0 | 381 |

66% of `similar` pairs also share an entity and 80% share a topic. `similar` edges alone: average clustering 0.335, 53 components (largest 1385 items).

## Do links stay within a source?

Within-source share of each relation's item links, against the same share with the source labels shuffled across items (5000 shuffles, seeded; links kept). p: one-sided permutation p-value (the smallest possible is 1/5001). Source assortativity: 1 = links only within a source, 0 = links ignore the source.

| relation | item pairs | within-source share | if sources were shuffled | permutation p | source assortativity |
|---|---:|---:|---:|---:|---:|
| entities | 164047 | 18.6% | 5.3% | 0.0002 | 0.136 |
| topics | 146213 | 20.3% | 5.3% | 0.0002 | 0.131 |
| similar | 4862 | 54.9% | 5.3% | 0.0002 | 0.519 |
| entities, topics or similar | 268892 | 15.9% | 5.3% | 0.0002 | 0.104 |

## Most central nodes

Betweenness centrality: the share of shortest paths between other nodes that pass through a node (a bridge).

| node type | nodes | mean betweenness | top 3 by betweenness |
|---|---:|---:|---|
| item | 1439 | 0.0012 | The latest AI news we announced in October 2026 0.014, Enabling a new model for healthcare with AI co-clinician 0.012, Co-Scientist: A multi-agent AI partner to accelerate resear… 0.010 |
| source | 37 | 0.0018 | Nature 0.017, Hugging Face Blog 0.009, Google DeepMind Blog 0.008 |
| entity | 2508 | 0.0003 | United States 0.247, OpenAI 0.037, United Kingdom 0.033 |
| topic | 29 | 0.0115 | ai_research 0.059, software_engineering 0.041, ai_products 0.038 |

## Chi-square tests

Effect size: Cramér's V (0 = no association, 1 = complete). Test 1 counts each distinct (source, entity) pair once; test 2 counts every entity of the graph's items once, before the 2+ items filter.

| test | χ² | df | p | Cramér's V | cells with expected < 5 | n |
|---|---:|---:|---:|---:|---:|---:|
| source × entity type | 2527.6 | 108 | < 1e-300 | 0.362 | 3% | 6443 |
| source × entity type, without the outlier item | 2529.4 | 108 | < 1e-300 | 0.362 | 3% | 6421 |
| entity type × shared | 556.1 | 3 | 3.3e-120 | 0.190 | 0% | 15373 |

| entity type | in 1 item | in 2+ items | share in 2+ items |
|---|---:|---:|---:|
| location | 1153 | 509 | 30.6% |
| organization | 2845 | 699 | 19.7% |
| person | 4893 | 428 | 8.0% |
| product | 3974 | 872 | 18.0% |
