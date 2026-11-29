# results_v1: TransformerConv attention

Selected setting re-fitted for seeds 626, 627, 628, 629, 630; re-fitted scores match the saved predictions (largest difference 5.0e-07). Weights are the mean over the 4 heads of each item's softmax over its incoming neighbours. Attention shows what the model weighted, not why the label is right; the model imitates the persona labels.

## Attention share by neighbour type (test items)

Mean over the 364 test items of the share of an item's attention that goes to each neighbour type (mean ± std over seeds), next to that type's share of the item's edges (what uniform attention would give).

| layer | source | entity | topic | similar item |
|---|---:|---:|---:|---:|
| layer 1 attention | 0.156 ± 0.095 | 0.285 ± 0.099 | 0.181 ± 0.029 | 0.378 ± 0.023 |
| layer 2 attention | 0.394 ± 0.095 | 0.115 ± 0.028 | 0.129 ± 0.026 | 0.362 ± 0.083 |
| share of edges | 0.076 | 0.423 | 0.130 | 0.371 |

## Example items (seed 626, last layer)

Chosen by fixed rules: the two highest-scored hits, the lowest-scored miss, the highest-scored false alarm, and the highest-scored item that shares no entity with another item. Reader / persona: 1 = more_like_this.

### hit: For decades, scientists may have misunderstood how brain cells work (sciencedaily)

Score 1.000 (threshold 0.029); reader 1, persona 1. Attention by type: source 0.01, entity 0.00, topic 0.56, similar item 0.43.

| neighbour | type | weight | uniform |
|---|---|---:|---:|
| psychology_behavior | topic | 0.418 | 0.045 |
| Stanford scientists discover 3 hidden brain types behind ADHD and anxiety | similar item | 0.139 | 0.045 |
| life_sciences | topic | 0.137 | 0.045 |
| Mice slept 70% less after scientists switched off these brain cells | similar item | 0.079 | 0.045 |
| The energy of thought | similar item | 0.074 | 0.045 |
| Why are we conscious? Nature investigates the theories | similar item | 0.068 | 0.045 |

### hit: The energy of thought (aeon)

Score 1.000 (threshold 0.029); reader 1, persona 1. Attention by type: source 0.01, entity 0.00, topic 0.62, similar item 0.37.

| neighbour | type | weight | uniform |
|---|---|---:|---:|
| psychology_behavior | topic | 0.344 | 0.077 |
| philosophy_ethics | topic | 0.157 | 0.077 |
| For decades, scientists may have misunderstood how brain cells work | similar item | 0.131 | 0.077 |
| life_sciences | topic | 0.122 | 0.077 |
| Why are we conscious? Nature investigates the theories | similar item | 0.100 | 0.077 |
| Mindreading: Understanding Others’ Thoughts and Feelings | similar item | 0.049 | 0.077 |

### miss: What happened to King Harold's children after the battle of Hastings? (historyextra)

Score 0.000 (threshold 0.029); reader 1, persona 0. Attention by type: source 0.99, entity 0.01, topic 0.00, similar item 0.00.

| neighbour | type | weight | uniform |
|---|---|---:|---:|
| HistoryExtra | source | 0.992 | 0.250 |
| England | entity | 0.005 | 0.250 |
| history | topic | 0.002 | 0.250 |
| world_affairs | topic | 0.001 | 0.250 |

### false alarm: The Gemini app is now available on lower-memory Android devices. (google_ai)

Score 1.000 (threshold 0.029); reader 0, persona 1. Attention by type: source 0.01, entity 0.01, topic 0.50, similar item 0.47.

| neighbour | type | weight | uniform |
|---|---|---:|---:|
| ai_products | topic | 0.401 | 0.056 |
| consumer_tech | topic | 0.104 | 0.056 |
| Gemini Intelligence: New features, on more devices | similar item | 0.097 | 0.056 |
| Introducing Gemini 3.7 Flash | similar item | 0.095 | 0.056 |
| Android’s DIY widgets are a bit of vibe-coding fun | similar item | 0.073 | 0.056 |
| Gemini 3.1 Pro: A smarter model for your most complex tasks | similar item | 0.072 | 0.056 |

### isolated: This dietary supplement may have an unexpected benefit for the brain (sciencedaily)

Score 0.996 (threshold 0.029); reader 0, persona 1. Attention by type: source 0.02, entity 0.00, topic 0.51, similar item 0.46.

| neighbour | type | weight | uniform |
|---|---|---:|---:|
| psychology_behavior | topic | 0.276 | 0.067 |
| life_sciences | topic | 0.154 | 0.067 |
| New nose drops restore youthful memory and fight Alzheimer’s in aging mice | similar item | 0.120 | 0.067 |
| health_medicine | topic | 0.085 | 0.067 |
| Scientists discover a surprising link between weak bones and faster brain aging | similar item | 0.065 | 0.067 |
| Common sleep and anxiety drugs could be harming aging brains | similar item | 0.064 | 0.067 |
