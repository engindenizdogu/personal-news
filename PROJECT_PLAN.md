# Project plan: EM 626 course project

A smaller, course-sized version of personal-news that tests the **recommendation** part of the product: can a graph model learn what one reader finds relevant?

Course: EM 626 AI/ML for Systems (Stevens). Author: Engin Deniz Dogu (solo). Proposal: `docs/Project Proposal.docx`.

## Research question
Does graph structure improve relevance prediction over item text alone? Models train on labels from an LLM that rates items as a written reader persona; they are **tested only on the reader's own ratings** (decided Nov 27, after the midterm feedback). How well the persona agrees with the reader is reported as a result of its own.

## Midterm feedback (Nov 9, 91/100)
> The 9-point deduction reflects limited validation of entity extraction, insufficient interpretation of the sparse shared-entity finding and ambiguity between reader ratings and agent-generated labels in the evaluation plan. For the final, audit normalization, explain the sparsity implications and reserve genuine reader ratings for testing.

| Point | Response |
|---|---|
| Audit normalization | Framed with the course's "verification ≠ validation" (Week 6): the midterm had verification only (schema, grounding, aliases). Validation in three steps (decided Nov 27): (1) expert check of a seeded ~50-item sample: precision, type accuracy, recall on ~20 short items; (2) spaCy NER as an independent reference: agreement on all items, its own precision/recall on the hand sample; (3) rule checks over all items (type conflicts, near-duplicate names, high-degree entities), with merges approved by hand, giving a raw and a vetted entity graph (Week 6, "Validated System Model Creation"). Results in `VALIDATION_LOG.md` and the report |
| Explain sparsity | Share of items with no item neighbor, before and after: topic-overlapping sources, better alias merging, `about` and `similar` edges. Report model results separately for connected and isolated items. Sparse links mean a GNN has little to pass to many items and behaves like the text-only model there |
| Reader vs. agent labels | Persona labels train and validate; reader ratings are the test set only. Persona–reader agreement (Cohen's κ) on the test items |

## Scope
| In scope | Out of scope (stays in `docs/notes/` for the product) |
|---|---|
| RSS/Atom feeds chosen by hand (9 at the midterm; more added that overlap in topic) | Websites without feeds, sitemap diffing, HTML listings, browser fallback |
| Historical backfill plus a scheduled re-fetch (launchd, every 6 h) | Admission gate, probing, recipes, check intervals, health checks |
| LLM enrichment with code checks | Self-healing |
| LLM persona labels for training; the reader's ratings in a small web form for testing | Accounts, multiple users, email delivery |
| Graph models vs. non-graph baselines | Most of the security baseline (we only fetch feeds we picked) |
| A digest note grounded in model output | |

## Pipeline
`sources → collection → LLM enrichment → relevance model (graph) → digest`, with the reader's ratings closing the loop.

1. **Set sources:** RSS/Atom feeds in `config/feeds.yml`. New feeds are picked to overlap in topic with the existing ones (AI labs, tech news), so items share more entities. Items per source capped (seeded sample) so no source dominates (OpenAI had 560 of 824 items on Nov 27).
2. **Collect (code):** fetch and parse with `feedparser`; normalize URLs; dedupe; append to `data/items.jsonl`. Scheduled every 6 h with `pnews.schedule` (launchd).
3. **Enrich (LLM for entities, decision model for topics, code checks):** decided Nov 27: the chat LLM extracts entities (free text); decision models, which can only answer the questions they are given, assign topics and persona labels.
   1. Topic list written by hand (decided Nov 27; replaces free-form tagging): general news sections plus finer tech topics, ~25–30 in total, frozen in `config/topics.yml`. A general-only list would put most items under "Technology" and make that topic node uninformative.
   2. Per item: entities from the chat LLM (`pnews.enrich`, prompt `entities_v1`, unchanged since the midterm). Topics from a decision model (`pnews.topics`, `typesafe/jev-1.14`): one yes/no question per topic, P(yes) for every topic; rule: P ≥ 0.5, at most 3, at least the most likely one. The probabilities can serve as `about` edge weights. No post types (dropped Nov 27).
   3. Code checks: entity schema valid, entities appear in the item text, aliases merged (invalid output: one retry, then no entities); topic answers must be probabilities for known topic ids, refusals count as not answered. Cache every output by input hash.
4. **Label:**
   1. **Persona labels (decision model):** the reader writes a persona once (`prompts/persona_v1.md`), before seeing any labels. A decision model (`perplexity/pplx-decider-v1.2`, a different vendor from the entity LLM and the topic model) answers one choice question per item, with a probability for each class, rating every item *more like this / neutral / show less* from title, source and summary. Cached by input hash with model and prompt version. These labels train and validate the models.
   2. **Reader ratings (manual):** the reader rates the test items in a small form, same three classes, same fields shown (not LLM labels or persona labels). Random order; timestamp every rating. Target 500–1,000 items. These ratings are used only for testing and for the agreement check.
5. **Embed:** title + article text (up to 2,500 words, the labeller's cut; feed summary where there is no article text) with a local `sentence-transformers` model, `nomic-ai/modernbert-embed-base` (`pnews.embed`, `config/embed.yml`, pinned revision, prefix `classification: `). These vectors are the item features. Decided Nov 28: `nomic-embed-text-v1.5` (chosen Nov 27 for its 8k context) does not run on transformers 5; its successor modernbert-embed-base has the same recipe, prefixes, 768 dimensions and 8k context and needs no remote code (author's choice). The source name is not embedded: the source reaches the models as its own feature and edge.
6. **Build the graph (code):** nodes are items, sources, entities, topics. Edges: `from` (item→source), `mentions` (item→entity), `about` (item→topic), optional `similar` (item↔item by embedding). Saved as PyG `HeteroData`, plus statistics (nodes, edges, degree distribution).
7. **Split (decided Nov 27):** at the collection freeze date (Nov 27), keep the most recent 150 items per source, then split **within each source by publish time**: oldest 60% train, next 15% validation, newest 25% test (~1,427 items → ~357 test). Chosen over a prospective test (items after a cutoff as test): that would give ~200–300 test items skewed to high-volume news and science feeds with ~18% positives, vs. every source represented and ~30% positives here. Limitation for the report: across sources, a training item can be newer than a test item. `pnews.split` writes the assignment; collection stops at the freeze date.
8. **Train:** graph models and baselines (below). Tune on validation only.
9. **Evaluate:** test set, 5+ seeds, mean ± std; results for test items that share no entity with another item, read from the saved test predictions (midterm feedback). No ablations (see Models and evaluation). Every model is scored on the test items twice: against the reader's ratings (**main result**) and against the persona labels (secondary: how well it learned the stand-in); plus persona labels vs. reader ratings (κ). Persona labels are never the main test labels (midterm feedback).
10. **Feedback:** a digest note for the reader and the system engineer, drafted by an LLM from the model's outputs only and checked claim by claim.
11. **Stretch:** LLM judge comparison; rerun on a slice of Microsoft's MIND dataset (also shows the multi-user case).

## Models and evaluation
- **Task:** node classification of items. **Main task: binary**, "more like this" vs. rest (decided Nov 27: show_less is 4.1% of persona labels, ~14 items in a 25% test set after the cap, too few to score). Models are binary only (decided Nov 28 with the author: no 3-class models); the 3 classes appear only in the persona–reader agreement table.
- **Models (decided Nov 28 with the author):**
  - **Non-graph baselines:** source-only (each source's smoothed share of more_like_this in train); logistic regression, random forest and gradient-boosted trees, each on two feature sets: (a) the item embedding only, (b) the embedding + source one-hot (37) + topic multi-hot (29), the same one-hop information the graph gives, flat. Entities stay graph-only (2,508 sparse columns would swamp 851 training items). If a GNN beats (a) but not (b), the gain is knowing the source and topics, not message passing.
  - **Graph baseline:** label propagation on the `similar` edges (cosine-weighted, normalized): train labels spread to neighbours; no text features, no trained weights. Shows whether liked items sit next to each other.
  - **Graph models**, sharing input layers and training loop so each comparison isolates one thing: **MLP** control (same layers, no message passing); **GCN** (required baseline) on one graph of all four node types with edge types ignored, a per-type input layer mapping item embeddings / source, entity type and topic one-hots to the hidden size; **TransformerConv** (the Transformer comparison) on the same graph with a learned embedding per edge type in the attention, which also returns attention weights for explanations. 2 layers, hidden size ~64 (851 training labels). HGT not used: separate weights per node and edge type is many parameters for 851 labels, and PyG's HGT layer does not return attention. GraphSAGE only if time allows.
- **Training and selection:** binary cross-entropy weighted for the ~24% positives (class weights for the baselines); small hyperparameter grid per model, chosen by mean validation PR-AUC over seeds; early stopping on validation PR-AUC for the neural models; decision threshold per run tuned on validation for F1. Test scored only on an explicit final run.
- **Metrics:** F1 and PR-AUC for more_like_this (relevant items are rare), plus precision, recall, accuracy and Cohen's κ; mean ± std over 5 seeds; training time per run. Reference line: the persona labels' own score against the reader.
- **No ablations (decided Nov 28 with the author, after the final run):** the course asks for a GCN, a non-graph baseline and a Transformer comparison, not ablations, and the MLP vs. GCN comparison already shows what the graph adds as a whole. The proposal promised edge-type ablations (with and without entity, topic and similar-story edges); the report says they were dropped and why. Hub entities (`max_entity_share`) are not tested either. Sparsity (midterm feedback) is answered with the graph statistics plus results for entity-isolated vs. connected test items, read from the saved test predictions with no new training (14 isolated test items, so with a caveat).
- **Leakage:** training labels are persona labels, test labels are the reader's ratings. Item features never include either label or anything derived from them. The topic list is written by hand, without looking at labels. Tuning uses persona labels on the validation split only; the reader's ratings are scored once per final run.

## Timeline
Today is Friday, November 6. Dates are Monday–Sunday weeks.

**Submission deadline: Sun Dec 6** (class site, checked Nov 27). The former Dec 7–13 week is folded into the final week below.

### Weekend setup: Sat Nov 7 – Sun Nov 8 (midterm prep)
- [x] Repo setup: `git init`, `uv` project, `.gitignore`, folder layout (see `CLAUDE.md`)
- [x] Pick 5–10 feeds; check how many items each feed exposes. 9 feeds in `config/feeds.yml`; Hacker News and Business Insider dropped, HackerNoon added
- [x] Fetcher → `data/items.jsonl` (`pnews.collect`). No separate backfill: history is what each feed exposes, filtered to items published since 2026-01-01 (`--since 2026`); Wayback backfill considered and not built
- [x] Article text with trafilatura → `data/content.jsonl` (`pnews.content`): sample of 5+ items per source for the midterm graph
- [x] Enrichment prompt, JSON schema and validator: entities on the content sample (free-form tagging and post types moved to week 1). 45 items, `z-ai/glm-5.3-flash` via OpenRouter, $0.016
- [x] Graph builder v0 and statistics (nodes, edges, degree distribution, a plot): `pnews.graph`, `report/tables/graph_v0_stats.md`, `report/figures/graph_v0_*.png`
- [x] Pipeline diagram (`report/midterm.md`)
- [x] Graph statistics notebook: centrality, source homophily, chi-square tests (`notebooks/graph_stats.ipynb`)
- [x] Status note: next steps, where labels come from, baselines, metrics (last slide of the midterm deck)

### Midterm presentation: Mon Nov 9
Deliverables required by the course:
- [x] Pipeline diagram (LLM components, graph construction, graph model, evaluation)
- [x] Preliminary LLM-generated components (fetcher, enrichment extractor)
- [x] First version of the graph (partial is fine) with basic statistics
- [x] Status note: next steps, label source, baselines, evaluation metrics. Presented: scale to ~25 sources and ~1,000 items; manual labels in 3 classes; GCN/GraphSAGE and TransformerConv vs. random forest and gradient-boosted trees; macro-F1 and PR-AUC on a time-based split, mean ± std over seeds

### Weeks 1–3: Nov 9 – Nov 26 (slipped)
The original weeks 1–3 were not done; their items are folded into the revised schedule below (Nov 27). The feeds were fetched only once (Nov 8), so items that short-history feeds (BBC, Nature, HackerNoon) published and dropped between Nov 8 and Nov 27 are lost. Dropped from the plan: free-form tagging (topic list written by hand instead) and rating the whole dataset by hand (persona labels instead).

### Catch-up: Fri Nov 27 – Sun Nov 29 (data)
- [x] Scheduled fetch running (`pnews.schedule`, launchd every 6 h). Nov 27: agent uninstalled; the author runs the pipeline by hand daily (README, section 0). Installed Nov 27; first run blocked by macOS folder access under `~/Desktop`, fixed by moving the repo to `~/Code` and reinstalling
- [x] Add feeds that overlap in topic with the current ones; check each one's history; per-source cap. Nov 27: 6 tech/AI feeds added (Hugging Face, Google AI, Simon Willison, TechCrunch AI, The Verge AI, NVIDIA; +304 items), then 11 non-tech feeds in groups of 2+ per topic: business, science/environment, world news, health (+322 items; 1,658 total from 26 feeds). Non-tech feeds are chosen without regard to the persona, so feed choice doesn't encode the reader's interests. Then 11 history, philosophy and social science feeds (+290 items; 1,948 total from 37 feeds). Cap decided Nov 27: **150 items per source** in the modeling dataset, **the most recent 150** by publish date (author, Nov 27; replaces the seeded sample). Applied when the split is built, not in `collect`: the archive stays complete, so the cap can change without refetching. About 1,420 items, largest topic ~17%, test set ~355 items at 25%
- [x] Persona written by the reader (`prompts/persona_v1.md`, Nov 27, before any labels; 5 statements: 2 likes, 3 dislikes)
- [x] Topic list written and frozen (`config/topics.yml`, frozen Nov 27: 29 topics, no splits; the four AI/software topics at 17–23% are driven by OpenAI and Hugging Face volume and fall to ~15% with a per-source cap of 100). Draft of 29 topics on Nov 27 (tech/AI split finer: ~58% of items come from tech sources); accepted by the author. Topics assigned by a decision model (Jev) instead of the LLM (`enrich_v2` prompt written, then withdrawn unused). Pilot Nov 27: 111 items (3 per source), $0.014, no errors or refusals; 13 items with no topic ≥ 0.5, mostly disasters/accidents (no topic for them) and philosophy outside ethics (description too narrow). Nov 27: `philosophy_ethics` description widened; no disasters topic (author's decision). Next: run all items, review the spread, freeze
- [x] Post types: dropped (Nov 27). Keep it simple: the only classification is the reader's preference; source and topics carry most of that signal
- [x] Article text for all items (`pnews.content`); review coverage per source. Nov 27: 1,899 of 1,956 items (97.1%) after retrying 105 Hugging Face pages that had failed with HTTP 429. Permanent failures use the feed summary: robots.txt disallows HackerNoon (40) and HistoryExtra (6); Pew 403 (5); no extractable text (6)

### Final week: Nov 30 – Dec 6 (everything; submission Dec 6)
In dependency order. If time runs short, cut from the bottom of each group, never the course deliverables (GCN baseline, Transformer-based comparison, non-graph baseline, feedback note, report, end-to-end script).

Data and labels
- [x] Enrichment on all items: entities (`pnews.enrich`) + topics (`pnews.topics`) from the frozen list. Nov 27: 1,956/1,956 items ok for both; 15.8 entities per item; 184 items with no topic ≥ 0.5 (top topic used); topics cost $0.28 in total
- [ ] Entity validation (midterm feedback; after the full entity run). Nov 27: automated parts run; the two hand steps are deferred (author's decision) and stay open. Sizes seen: 925 entities in the 50-item sample, 413 review rows; proposed when resumed: 8 random entities per item + full recall items, top 100 review rows by impact:
  - [ ] (1) Expert check: seeded sample of ~50 items across sources; worksheet with each entity and its context; the author marks correct / wrong type / not an entity / wrong name, and lists missed entities for ~20 short items. Precision, type accuracy, recall, by entity type and tech vs. non-tech
  - [x] (2) spaCy NER on all items (types mapped to ours): LLM–spaCy agreement (`report/tables/entity_spacy_agreement.md`; spaCy finds 71% of LLM entities, agrees on type for 11% of products). spaCy's precision/recall on the hand sample waits for step (1)
  - [ ] (3) Rule checks on all items: same entity with different types, near-duplicate names, high-degree entities; author approves merges/type fixes (alias table); distinct entities and items with no shared entity, before and after
- [x] Persona labelling with `perplexity/pplx-decider-v1.2` (decision model, one choice question), cached (`pnews.label`). Labeller and the reader's rating form see the same text: source, title and full article text up to 2,500 words (decided Nov 27: as much information as compute allows; the reader can skim). Limit kept at 2,500 (author, Nov 27): 91% of items fit whole (median 907 words); the 176 longer ones keep their first 2,500 words. Pilot Nov 27: 111 items (3 per source), $0.0036, no errors; more_like_this 32%, neutral 67%, show_less 2% (few listicles, celebrity or fear pieces in these feeds), mean probability of the chosen label 0.80. Proposed: binary task (more_like_this vs. rest) as the main task, 3-class reported alongside. Full run Nov 27: 1,956/1,956 ok, $0.068 in total; more_like_this 583 (29.8%), neutral 1,293 (66.1%), show_less 80 (4.1%: mostly tutorials, plus celebrity and listicle items); mean probability of the chosen label 0.80 / 0.81 / 0.73; 62 items below 0.5. With the cap of 150: 1,427 items, 408 / 964 / 55. Labels depend strongly on the source (0% more_like_this for news wires, 100% for 1000-Word Philosophy), so a source-only baseline is needed to show what the graph adds. **Persona revised Nov 27 (`persona_v2.md`, after this first pass):** the opinion/essay line (biology, philosophy, history) was too broad (126 non-tech items marked more_like_this, many of them explainers without an argument); replaced by psychology and neuroscience, plus American history. v1 labels stay in the cache; the report notes the revision. v2 full run Nov 28: 1,986/1,986 ok, $0.068; more_like_this 555 (27.9%), neutral 1,341 (67.5%), show_less 90 (4.5%); 90.3% of labels unchanged from v1
- [x] Collection **frozen Nov 27** (author: enough data to start training on Nov 28; 1,986 items from 37 sources, the last collect run on the evening of Nov 27), then split (`pnews.split`, per-source time split 60/15/25 on the most recent 150 per source); test items known. Done Nov 28 (`pnews.split`, `split_v1`): 1,457 items after the cap; train 859, validation 226, test 372; more_like_this share 23.5% / 27.4% / 27.7%
- [x] Rating form (Streamlit); rate the test items. Form built Nov 28 (`app/rate.py`). Rated Nov 28 (author, 17:16–19:03 UTC): 372/372 test items, 393 rows (19 re-rated, last counts), text hashes all match the labeller's input; median 4.6 s per item, 111 under 3 s (agreement with the persona about the same for fast and slow ratings). Reader: more_like_this 102 (27.4%), neutral 195 (52.4%), show_less 75 (20.2%)

Graph and models
- [x] Embeddings; graph builder v1 with features, `about` and `similar` edges. Nov 28: `pnews.embed` built (modernbert-embed-base, see step 5); full run by the author. Graph v1 built in code (`config/graph.yml`), decided with the author: split items only, all three parts in one graph (transductive, masks, no labels); entities in 2+ items (2,582 instead of 15,576; same item links); hub entities kept (`max_entity_share` is in the code but not tested, since there are no ablations (decided Nov 28); at 5% it would drop 13: United States 405, OpenAI 200, United Kingdom 141, China 125, ...); `about` edges weighted by topic probability; `similar` = kNN k=5 with a minimum cosine chosen from the cosine distribution after the embedding run. Embeddings run by the author Nov 28 (1,986 items, none over the token limit). Built Nov 28: 4,105 nodes; 1,457 from, 13,620 mentions, 2,667 about, 4,917 similar (min_cosine 0.75 = 95th percentile of random-pair cosine; random pairs median 0.60), one connected component. Exclusion list (`config/exclude.yml`, Nov 28, author): 16 Pew report section pages (Methodology, Acknowledgments, Appendix; 8 train / 2 validation / 6 test) and 2 Google AI/DeepMind cross-posts whose test copy duplicated a train item (cosine 1.000); dropped from the graph, training and scoring, split file unchanged. After it: 1,439 items (851 / 224 / 364), 4,862 similar pairs. Sparsity (midterm feedback, in the graph stats table): 59 items (4.1%) share no entity with another item (35 train, 10 validation, 14 test); 0 after adding topics; `similar` alone leaves 50 (3.5%); entities, topics or similar together: 0. Results for connected vs. entity-isolated items: read from the saved test predictions (only 14 test items, so with a caveat). Statistics notebook moved to v1 and rerun Nov 28 (`notebooks/graph_stats.ipynb`, section 7 has the reading): diameter 7, mean path 3.76; the median item reaches 163 items through entities and 176 through topics but 6 through `similar` (hub-driven entity/topic neighbourhoods, a risk of over-smoothing); within-source share of links: entities 18.6%, topics 20.3%, similar 54.9% vs. 5.3% by chance (p = 0.0002); United States betweenness 0.25 (7× the next entity); source × entity type V = 0.36; person entities shared by 2+ items 8% vs. 18–31% for other types (V = 0.19)
- [x] Baselines: source-only; logistic regression, random forest, gradient-boosted trees on feature sets (a) embedding and (b) embedding + source + topics; label propagation on `similar` edges — built Nov 28 (`src/pnews/models/baselines.py`, `config/models.yml`), tested on synthetic data; run Nov 28 (see the final run below)
- [x] MLP control and GCN on one graph of all four node types; multi-seed runner (validation selection; test only on the final run) — built Nov 28 (`src/pnews/models/gnn.py`, `src/pnews/train.py`); `--check` on the real inputs: 1,439 items (851 / 224 / 364), all 364 test items rated, 4,013 nodes, 44,592 edges, 7 edge types; run Nov 28
- [x] TransformerConv with edge-type embeddings (course deliverable: Transformer-based comparison). GraphSAGE only if time allows — built Nov 28 (same module; returns attention weights per layer and head); run Nov 28. GraphSAGE not built
- [x] Final run by the author (all models, test scored once). Nov 28, code at `e6e79ce`, 290 runs (11 models, 2–8 grid points, 5 seeds), `report/tables/results_v1.md` and `results_v1_validation.md`. Reader ratings (main; 100 of 364 more_like_this, chance PR-AUC 0.27): every model PR-AUC 0.42–0.51, F1 0.38–0.49; best random forest on embedding + source + topics (PR-AUC 0.51, F1 0.49), GCN 0.49 / 0.45, TransformerConv 0.42 / 0.43, source-only 0.45 / 0.46. None reaches the persona labels themselves (PR-AUC 0.60, F1 0.49), and the best is 0.06 PR-AUC above source-only: the models imitate the persona (persona PR-AUC up to 0.82) and the persona agrees with the reader only at κ 0.29. Persona labels (secondary): GCN 0.82 ≈ logistic regression on embedding + source + topics 0.82 > MLP 0.79 > source-only 0.59. Validation PR-AUC is ~0.1 above test persona PR-AUC for every model (source-only 0.80 → 0.59): validation positives sit in sources with many training positives (DeepMind 14 of 15, Hugging Face 16 of 23, Simon Willison 5 of 5), test positives are spread over sources with few (Aeon, ScienceDaily, Guardian Philosophy, The Conversation); report the validation numbers as selection scores only. Checks: selected grid points interior or on a flat edge, except gradient boosting (learning rate 0.1 and 31 leaves both at the upper edge, still rising by 0.004–0.007); neural best epochs 32–264 of 300; 6 of 40 GCN runs reached the 300-epoch cap (learning rate 0.003, not in the selected setting); F1 thresholds tuned on validation transfer poorly (MLP reader recall 0.34), so PR-AUC is the fairer comparison
- [x] Persona–reader agreement (Cohen's κ) on the test items (`pnews.agreement`, `report/tables/persona_reader_agreement.md`). Nov 28, all 372 test items: 3 classes 52.7%, κ = 0.16; binary 72.3%, κ = 0.31; persona F1 0.50. **On the 364 scored test items (after the exclusion list):** 3 classes 53.3%, κ = 0.16; binary 71.7%, κ = 0.29. Persona labels as a predictor of the reader's more_like_this: precision 0.49, recall 0.49, F1 0.49 (101 vs. 100 items, half shared): the reference line for models trained on persona labels. The reader marks general news show_less (Pew, BBC, Al Jazeera, Guardian World) where the persona says neutral (reader 75 vs. persona 22 show_less), which is most of the 3-class gap; within-source disagreements on OpenAI, Nature, Hugging Face, ScienceDaily; 1000-Word Philosophy 3/3 for the reader vs. 0 for persona v2
- [x] Results for connected vs. entity-isolated test items, read from the saved test predictions (no new training; 14 isolated items, so with a caveat). Edge-type and hub ablations dropped (author, Nov 28: not a course requirement). Done Nov 28 (`pnews.sparsity`, `report/tables/results_v1_sparsity.md`): only 1 of the 14 entity-isolated test items is a reader positive (4 persona), so per-group F1/PR-AUC is not computed (author's choice); the table measures instead how far the GCN and TransformerConv predictions move from the MLP (same network without the graph). Isolated items move as much as connected ones: GCN percentile-rank shift 0.145 vs. 0.112, decision flips 12.9% vs. 14.3%; TransformerConv 0.095 vs. 0.112, 18.6% vs. 14.8%; items without a `similar` edge the same (GCN 0.173 vs. 0.111). So the midterm concern (a GNN behaves like the text-only model where entity links are missing) does not hold here: those items still get messages through their source and topics, which is also why no item is isolated in graph v1
- [ ] Attention-based explanations for a few items

Integration and write-up
- [ ] Digest note with a grounding check
- [ ] One end-to-end script from raw feeds to final outputs. Development stays modular in `src/pnews/`; at the end, build one final file (notebook or bundled `.py`) that runs every stage and ships with `config/`, the enrichment cache, persona labels and ratings. Confirm the expected format with the professor
- [ ] README with reproduction steps and fixed seeds
- [ ] Report (~10 pages): design and key decisions, results with figures and metrics, limitations and threats to validity
- [ ] Appendices: prompts (with LLM and version), pipeline diagram, which components were LLM-generated vs. handwritten
- [ ] Slides
- [ ] Fresh-clone reproduction check
- [ ] Stretch, only if everything above is done: LLM judge (zero-shot)

### Final presentation: Mon Dec 14 (to confirm against the Dec 6 submission date)

## Course deliverables checklist
- [ ] Pipeline design with data flow, module boundaries and validation steps
- [ ] LLM-generated components, with all prompts saved (LLM and version) in `prompts/`
- [ ] Report states which components were LLM-generated and which were written by hand
- [ ] Validation log: test inputs, expected vs. actual, fixes made (`VALIDATION_LOG.md`)
- [ ] Single script or notebook that runs end to end
- [ ] Fixed seeds and a README for reproduction
- [ ] Baseline GCN; Transformer-based comparison (accuracy/F1, training time, stability across seeds, interpretability)
- [ ] Non-graph baseline
- [ ] Train/validation/test split, several seeds, mean ± std
- [ ] Plain-English feedback grounded in model results
- [ ] Report (~10 pages) with prompts and pipeline diagram as appendices

## Risks
| Risk | Mitigation |
|---|---|
| **Too few items with 5–10 feeds.** Many feeds expose only 10–20 recent items | Prefer feeds with long histories or higher volume. Check counts during setup; if the total is under ~400 items, add feeds |
| Few relevant items; one rater | Macro-F1 and PR-AUC; discuss taste drift using rating timestamps; a 500+ item test set gives more positives to score PR-AUC on |
| Persona labels differ from the reader's taste | Expected; measured with κ on the test items. Results are read as "trained on a stand-in, tested on the reader" |
| Submission Dec 6: 9 days from Nov 27, no buffer | Work in dependency order; cut stretch goals, then attention explanations, before any course deliverable (ablations dropped Nov 28) |
| The graph doesn't beat the text baseline | A valid result; the MLP vs. GCN comparison, the two baseline feature sets and label propagation explain why. Happened in results_v1: GCN ≈ logistic regression on embedding + source + topics |
| LLM variability | Closed topic list, schema checks, cached outputs, logged prompts and model versions |
| Rating takes longer than expected | Rate a little every day from week 1 |

## Ideas to explore
- ~~**Jev for topic assignment**~~ Adopted Nov 27 via OpenRouter's decisions API (`typesafe/jev-1.14`, `pnews.topics`); see step 3. ([TypeSafe AI](https://typesafe.ai/blog/introducing-system-one-models-and-jev)). A "System One" model that only returns values from a set of outputs defined in advance (up to 255 choices), with a calibrated probability for each. That fits step 3.2: assigning topics from the frozen list and post types from the closed set. Possible uses:
  - Use Jev in place of the OpenRouter LLM for topic and post-type assignment, or compare the two on a sample in `VALIDATION_LOG.md`.
  - Use its probabilities as `about` edge weights or as item features.
  
  It can't generate free text, so it can't do the free-form tagging (3.1), likely not open-ended entity extraction, and not the digest note; those stay with the OpenRouter LLM. Caveats: early access with a waitlist, and the claims in the post are self-reported. Request access early; don't put it on the critical path.

- ~~**Persona labelling (suggestion, not the plan).**~~ Adopted Nov 27: see step 4 of the pipeline.

- **Feedback loop (proposed by the author Nov 27; after the Dec 6 submission, or as the report's future-work section).** Run the pipeline on new items, show them with the model's prediction in the UI, and let the reader rate them; those ratings become training data for the next model version. Conditions: (1) ratings on test items never become training data, and feedback ratings go to their own file (items collected after the freeze), never read by the course evaluation; (2) the reader only sees what the model recommends, so feedback mostly corrects false positives; mix in a few random items and record which were recommended vs. random, so the bias can be corrected; (3) training then mixes reader ratings with persona labels (weighting to decide).

## Open questions
- ~~Report due date?~~ Submission Dec 6 (class site, Nov 27). Presentation date still to confirm
- ~~Commit data to git?~~ Decided Nov 7: commit `config/`, `data/items.jsonl`, ratings and the enrichment cache (feeds roll over, so a fresh clone cannot re-fetch history). Derived artifacts (embeddings, graphs, results) stay out.
