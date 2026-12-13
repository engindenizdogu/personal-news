# personal-news (EM 626 course project)

A personal news digest that learns what one reader finds relevant, using graph models.
**To check the results, go to the [tutorial](#tutorial-explore-and-reproduce-the-results).** The tutorial stands on its own; for a more detailed, step-by-step run of each stage, see [Working stage by stage (development)](#working-stage-by-stage-development).

## What the project does
The project follows 37 news and blog feeds (tech and AI, plus world news, business, science and environment, health, history, philosophy and social science) and tries to predict which new articles one particular reader would want to read. It turns the articles into a **graph**: articles are linked to their source, to the people, organizations, products and places they mention, to their topics, and to the articles most similar to them. Graph neural networks then learn from labelled articles and are compared with simpler models that ignore the links.

The pipeline, in plain words:

1. **Collect.** Read the RSS feeds and save every new article's title, link and date (`data/items.jsonl`). Collection stopped on Nov 27, 2026, with 1,986 articles, so that every later step works on a fixed set.
2. **Read.** Download each article's page and keep its main text (`data/content.jsonl`).
3. **Describe.** An LLM lists the entities each article mentions (people, organizations, products, places), and a decision model picks 1–3 of 29 topics. Code checks every answer: the output must have the right format, topics must come from the fixed list, and every entity must actually appear in the text. Answers are cached, so nothing is ever asked twice.
4. **Label.** A decision model is given a written description of the reader (a "persona") and labels each article *more like this*, *neutral* or *show less*. These persona labels are used for training. The reader also rated the test articles by hand. Those ratings are the real test and are never used for training.
5. **Split.** Within each source, the oldest 60% of articles are for training, the next 15% for validation (choosing settings) and the newest 25% for testing.
6. **Build the graph** of articles, sources, entities and topics. Each article also carries a text embedding: a vector that places articles with similar content close together.
7. **Train and test** 11 models with 5 random seeds each: a source-only baseline, logistic regression, random forests, gradient-boosted trees, label propagation, an MLP (a neural network without the graph) and two graph neural networks (GCN and TransformerConv). Settings are chosen on validation; the test articles are scored once.
8. **Explain and check.** Where TransformerConv's attention goes, whether the graph helps articles with few links, how often the persona agrees with the reader, and how accurate the extracted entities are.

**Experimental extension: the feed app.** The feed app shows articles collected after the freeze, ranked by the models. The reader rates what they see, and new model versions are trained on those ratings. Its results are kept separate from the course results above.

Scope, timeline and every decision: [`PROJECT_PLAN.md`](PROJECT_PLAN.md). Prompts: [`prompts/`](prompts/).

## Tutorial: explore and reproduce the results
This part is for graders and anyone who wants to check the results. It takes one command: `uv run python run_all.py` opens a dashboard that shows every result, and from there you can rerun the whole pipeline on your machine to see that the results come out the same. You need no API key or account, and nothing you do in the dashboard changes the project's files.

### Step 1: install
You need [uv](https://docs.astral.sh/uv/), a Python package manager, and an internet connection for this step.

```sh
git clone https://github.com/engindenizdogu/personal-news.git
cd personal-news
uv sync
```

`uv sync` installs Python 3.12 if needed, creates a private environment in `.venv/` and installs the exact versions the project was built with (PyTorch, PyTorch Geometric, Streamlit, spaCy and its English model, and others). The first time takes a few minutes. Nothing is installed globally.

Optionally, run the tests. There are 175 of them; they use small made-up data, need no network and take about a minute.

```sh
uv run pytest
```

### Step 2: add the data files
The repository holds almost everything: the collected articles, the cached LLM and decision-model answers, the labels, the reader's ratings, the hand-checked audit files, the configs and the result tables. Four data folders are not in git, either because they contain the publishers' full article text or because they are large derived files. They come with the submission. Copy them into `data/`:

| Folder or file | What it is | What needs it |
|---|---|---|
| `data/content.jsonl` (22 MB) | the article text | the pipeline rerun (it stops at once without it) |
| `data/embeddings/` (8 MB) | the text embeddings | the rerun; without them it computes them again (downloads a ~600 MB model) |
| `data/results/` (4 MB) | the saved test predictions | the rerun's comparison of predictions |
| `data/feed/` (6 MB) | the feed app's snapshot and graph layout | the feed app page |

The dashboard opens without them; the pages that need one say which file is missing.

### Step 3: open the dashboard
```sh
uv run python run_all.py
```

This starts a local web server and opens the dashboard in your browser at http://localhost:8501. Leave the terminal open while you use it, and press Ctrl+C there to stop it. Every page opens on a **Summary** tab that explains, in plain words, what the page shows and what came out; the other tabs hold the tables and figures. The menu on the left has these pages:

1. **Overview**: what the project is, the main findings, what v1 and v2 are, the pipeline as a diagram, and a glossary of the terms the other pages use.
2. **Pipeline**: rerun v1 (Step 4).
3. **Data and labels**: the sources, the split, the two kinds of labels (persona labels from the decision model, the reader's own ratings) and how often they agree.
4. **Graph**: what the graph looks like: counts, degrees, isolated articles, links per edge type, homophily, centrality and chi-square tests, and two figures.
5. **Model results**: the main result. The first table scores every model against the reader's own ratings, the second against the persona labels the models learned from. PR-AUC and F1 measure how well a model finds the articles the reader wants (higher is better); "± std" is the spread over the 5 seeds. The *persona labels* row shows how well the labeller itself predicts the reader: a rough ceiling for models that learn from it.
6. **Explanations**: what TransformerConv pays attention to, and how the graph models behave on articles that share no entities with others.
7. **Entity validation**: how accurate the LLM's entities are, checked by hand and against spaCy, and the clean-up rules.
8. **Feed app: v1 vs. v2**: the experimental extension as the reader used it, read-only. v2 was trained on the reader's own ratings and compared with v1 on new articles. The *v1 vs. v2 models* tab sets the two model families side by side as each was trained and scored (the report's Table 6): v1's models on the reader's test ratings and against the persona labels, v2's on its own validation ratings.
9. **Configs**: every config file, with what it sets.

### Step 4: rerun the pipeline
Open the **Pipeline** page, go to its **Run** tab and click **Run the pipeline**. The run takes about 8 minutes, and you can keep browsing the other pages meanwhile. While it runs, the tab shows each of the 16 stages with its time and the last lines of the log. The last stage compares every output of the rerun with the one in the repository (run times, dates and git commit ids are ignored, since they change on every run), and the log ends with the verdict: *20 of 20 outputs identical to the shipped ones* when everything matches. An output that is only *close* (numbers within 1e-4) or *differs* is listed above that line, and `data/rerun/comparison.json` has every output's detail and diff.

What the rerun does:
- It starts from the saved articles and their text. Collecting and downloading again would give different articles, because the feeds and pages have changed since.
- It rebuilds entities, topics and persona labels from the saved answers (the caches), with the API key withheld, so it costs nothing and cannot call a model.
- It repeats everything after that: split, embeddings, graph, training and test scoring, explanations, agreement and the entity checks.
- It writes only to `data/rerun/`. The results the dashboard shows are never overwritten.
- It trains MLP, GCN and TransformerConv: the neural models, and the ones the explanation stages need. Tick **All 11 models** to train every model (about 25 minutes, most of it gradient boosting). Tick **Recompute the embeddings** to compute them from scratch instead of reusing the saved ones.

**Stop** ends a run; the next run starts from scratch.

### If something goes wrong
- **"Port 8501 is already in use"**: another app is running there. Use `uv run python run_all.py --port 8502`.
- **The rerun stops with "missing input(s)"**: a data file from Step 2 is missing; the message names it.
- **The browser didn't open**: go to the URL printed in the terminal (`Dashboard: http://localhost:8501`).

### Reference: `run_all.py`
- **Dashboard** (Streamlit): every page starts with a Summary tab. Overview (findings, v1 and v2, the pipeline diagram, a glossary); Pipeline; Data and labels; Graph (statistics from `pnews.graph` and from the statistics notebook, figures); Model results (test, validation); Explanations (attention, connected vs. isolated items); Entity validation; the feed app (experimental extension: v1 vs. v2, and a v1 vs. v2 models tab from `report/tables/results_v1.json` and `data/versions/v2/candidates.json`) read-only; Configs. Every table is drawn the same way (markdown, numbers right-aligned). It writes nothing: the feed app has no rating, Fetch or Train buttons and doesn't log what it shows
- **Pipeline page / `--pipeline`**: runs every stage below in order, from step 3 on, into `data/rerun/` (git-ignored), never over the shipped results, then compares each output with the shipped one (identical / close / differs; run times, dates and git commits ignored): the log ends with the verdict and lists any output that is not identical; details and diffs in `data/rerun/comparison.json`. On the page's Run tab: start and stop buttons, the stages with their times and the live log (`data/rerun/pipeline.log`). Only one run at a time
  - No API calls: entities, topics and persona labels are rebuilt from the caches (`--limit 0`) with the API key withheld; a v1 item with no cached answer stops the run
  - Strictly v1: only items collected up to `freeze_at` (`config/split.yml`). The entity review (steps 3–4 of entity validation: boilerplate rule and review fixes) is the one part on all items, as in the report
  - Not rerun: collect and content (the feeds and pages have changed since; their outputs are inputs here), and the feed app's versions (shown as shipped)
  - Training: the quick run by default, MLP, GCN and TransformerConv with every grid point and seed (the models the attention and connected-vs.-isolated stages need); `--all-models` (or the page's checkbox) trains all 11. The comparison covers the models trained
  - Embeddings: reused from `data/embeddings/` where an item's text is unchanged, unless `--embed` (or the page's checkbox)
- **Data files** not in the repo (git-ignored), needed next to it: `data/content.jsonl` (article text; needed for the rerun), `data/embeddings/` (else recomputed), `data/results/` (the shipped test predictions, for the comparison), `data/feed/` (the feed app's snapshot and graph layout). `data/content.jsonl` and `data/feed/` hold publishers' full text, so they come with the submission, not in the public repo
- Options: `--port` (default 8501). Without the dashboard: `--pipeline` runs the same rerun in the terminal (`--all-models`, `--embed` as the checkboxes); the Run button starts it this way too
- Checked from a fresh clone (Dec 12): the branch cloned into an empty folder with only the four data files added; `uv sync`, `uv run pytest` (175 passed), every dashboard page and feed tab without an error, and the quick rerun identical to the shipped outputs. The first run needs internet only for `uv sync` (and for `--embed`)

## Working stage by stage (development)
The tutorial above is all you need to check the results. This part is for working on the project itself. It lists the commands the project was built with, one per pipeline stage, in pipeline order. `run_all.py` runs the same modules from step 3 on.

Unlike `run_all.py`, each command here reads and writes the project's own files under `data/` and `report/`. The steps that ask an LLM or a decision model (3, 3b, 3c) send only items they haven't seen before, and need an API key:

```sh
cp .env.example .env    # then fill in OPENROUTER_API_KEY (OpenRouter; a full run costs a few cents)
```

Run every command from the repo root.

### 0. Daily update (run by hand, once a day, until the collection freeze date)
During collection (until Nov 27) these five commands ran once a day: they added the day's new articles and processed them.

**Collection is frozen as of Nov 27, 2026** (1,986 items): don't run `collect` for the course project. The other steps are needed only if their inputs change (e.g. a new persona or topic list).

```sh
uv run python -m pnews.collect --since 2026   # new items from all feeds
uv run python -m pnews.content                # article text for items without a record
uv run python -m pnews.enrich                 # entities (LLM)
uv run python -m pnews.topics                 # topics (decision model)
uv run python -m pnews.label                  # persona labels (decision model)
```
- Every step is incremental: only new items are fetched or sent; everything else comes from the caches. A day's run is a few cents
- If `content` reports `http_error` 429 for a site (rate limit, as with Hugging Face on Nov 27), retry later with `uv run python -m pnews.content --retry-failed --source <id>`; the next `enrich`/`topics`/`label` run re-sends only the items whose text changed
- Some feeds roll over within a day or two (Al Jazeera: 25 items, all from one day; BBC World: ~2 days), so a once-a-day run misses some of their items. That only means fewer items from them, not biased data
- Collecting after the freeze (`freeze_at` in `config/split.yml`) is safe: the split, the graph, the models and the persona labels use only items collected up to that date. Later items are for the feed app (experimental extension in `PROJECT_PLAN.md`)
- Don't run two of these at the same time: the steps append to shared files without a lock.

### 1. Collect
Reads every feed in `config/feeds.yml` and adds the articles it hasn't seen before to `data/items.jsonl`. Each article gets an `item_id`, the key every later step uses.

```sh
uv run python -m pnews.collect             # fetch every feed in config/feeds.yml
uv run python -m pnews.collect --no-raw    # same, without saving raw XML snapshots
uv run python -m pnews.collect --since 2026  # keep only items published on/after 2026-01-01 (UTC)
```
- Input: `config/feeds.yml`
- Output: new items appended to `data/items.jsonl` (committed). Raw XML goes to `data/raw/feeds/<feed_id>/<timestamp>.xml` (git-ignored)
- Safe to re-run: items already stored are skipped. Prints a per-feed table (status, entries, new, duplicates, skipped), then the new-item count and the total number of distinct items in the output file
- `--since DATE` (`YYYY`, `YYYY-MM` or `YYYY-MM-DD`, UTC): skip items published before DATE and items with no date. Skipped items are not stored, but stay in the raw XML snapshot
- Options: `--feeds`, `--out`, `--raw-dir` override the default paths
- Each row starts with `item_id`, a 16-character hash of the normalized URL. It is the key that every later stage (content, enrichment, ratings, graph) uses to refer to an item

### 2. Content (article text)
Downloads each article's web page and keeps only its main text (no menus, comments or ads), so later steps can read the whole article, not only the feed's summary.

```sh
uv run python -m pnews.content --limit 20                 # try a small sample first
uv run python -m pnews.content --per-source 5             # at most 5 items from each source
uv run python -m pnews.content                            # every item without a content record yet
uv run python -m pnews.content --source deepmind          # one source (repeatable)
uv run python -m pnews.content --retry-failed             # also retry items whose last attempt failed
```
- Input: `data/items.jsonl`, limited to sources still listed in `config/feeds.yml` (items from removed feeds are skipped)
- Output: a separate file; `items.jsonl` is never modified. One record per attempted item appended to `data/content.jsonl` (git-ignored), keyed by `item_id`. Failed items still get a record, with `text` and `words` set to `null` and `status` saying why. Fields: `status`, `words`, `text`, HTTP details, extractor version. Raw HTML goes to `data/raw/html/<item_id>.html.gz` (git-ignored; `--no-html` to skip)
- Text extraction: [trafilatura](https://trafilatura.readthedocs.io/), main text only (no comments, tables, links)
- Polite fetching: respects `robots.txt`, at most one request per host per second, 20 s timeout, 5 MB page limit. A full run over ~800 items takes 15+ minutes
- Statuses: `ok`, `too_short` (< 50 words), `no_text`, `unsupported_type` (not HTML), `http_error`, `fetch_error`, `too_large`, `robots_disallowed`. A per-source table is printed at the end
- Safe to re-run: items that already have a record are skipped. With `--retry-failed`, a new record is appended and the latest one counts
- `--per-source N` takes the next N unfetched items from each source; `--limit N` caps the total
- Options: `--items`, `--feeds`, `--out`, `--html-dir` override the default paths

### 3. Enrich: entities (LLM)
Asks an LLM to list the organizations, people, products and places each article mentions. Code checks every answer and keeps an entity only if its mention appears in the text. These entities become nodes in the graph.

```sh
uv run python -m pnews.enrich --dry-run     # show the first inputs; no API calls, no files written
uv run python -m pnews.enrich --limit 5     # at most 5 API calls, to try it out
uv run python -m pnews.enrich               # every selected item not yet cached
uv run python -m pnews.enrich --limit 0     # only rebuild both outputs from the cache (no API calls)
```
- Options: `--source ID` (repeatable), `--all-items`, `--fixes` (review fixes file, default `config/entity_fixes.yml`), `--fixed-out` (the feed's file, default `<out>_fixed.jsonl`), and the input/output paths
- API key: `OPENROUTER_API_KEY` from `.env` in the repo root (git-ignored; template in `.env.example`). A variable already set in the shell takes precedence. `--env-file` points elsewhere
- Input: `data/items.jsonl` + `data/content.jsonl`. Items with a content record are used (article text; the feed summary when there is none). `--all-items` adds items without a content record. Only sources in `config/feeds.yml`
- Model and settings: `config/enrich.yml` (`z-ai/glm-5.3-flash` on OpenRouter, about $0.0004 per item; temperature 0, fixed seed, JSON mode, low reasoning effort, `max_tokens` 8000; only providers that honor all these parameters). Prompt: `prompts/entities_v1.md`. Article text is cut to 2,500 words. Each attempt stores the provider and `finish_reason`; an answer cut off at `max_tokens` counts as invalid
- Entity types: organization, person, product (any field, not only tech), location. Each entity has `entity_id` (`<type>:<normalized name>`), `name`, `type`, and `mention` (as written in the text)
- Checks in code: JSON and schema (one retry with the error, then no entities: `status: fallback`); each `mention` must appear in the input as a whole word, otherwise the entity is dropped and listed in `dropped`; names normalized (case, company suffixes, aliases in `config/entity_aliases.yml`) and duplicates merged
- Outputs (all committed): `data/enrichment/cache.jsonl`, the raw model answers keyed by input hash (model, prompt version, settings and messages), and two files of validated rows, one per item, rebuilt from the cache on every run, so the entity review (3d) never changes what v1 read:
  - `data/enrichment/entities.jsonl`: v1's entities (aliases above only); read by the graph (step 5) and everything built on graph v1
  - `data/enrichment/entities_fixed.jsonl`: the feed's entities (v2 on): also the merges and type fixes approved in the entity review (`config/entity_fixes.yml`) and the boilerplate rule: with `boilerplate_min_items` set in `config/enrich.yml`, a line that appears in at least that many items of the same source (a site banner, a "Recent articles" list) does not count for grounding, so an entity mentioned only there is dropped (`reason: mention only in boilerplate`). Each row records the threshold and whether review fixes were applied
- Safe to re-run: a cached input is never sent again. Editing the checks or the alias table needs no new API calls. Changing the model or the prompt version creates new cache entries
- Requests are spaced 4 s apart (free models allow about 20 a minute) and rate-limit errors are retried with backoff

### 3b. Topics (decision model)
Gives each article 1–3 topics from a fixed list of 29, by asking a decision model one yes/no question per topic. A decision model returns probabilities, not text, so it cannot invent a topic.

```sh
uv run python -m pnews.topics --dry-run          # show the first request; no API calls, no files written
uv run python -m pnews.topics --limit 1          # one request, to check it works and what it costs
uv run python -m pnews.topics --per-source 3     # pilot: first 3 selected items of each source
uv run python -m pnews.topics                    # every selected item not yet cached
```
- Model: a decision model on OpenRouter's decisions API (`POST /api/alpha/decisions`), `typesafe/jev-1.14`, settings in `config/decisions.yml`. It returns probabilities for fixed questions, never text, so it cannot invent or rename a topic. About $0.0001 per item. Same API key as enrichment
- Questions: one yes/no question per topic in `config/topics.yml`, keyed by topic id; wording in `prompts/topic_question_v1.md` with the topic's description filled in
- Rule (code, `config/decisions.yml`): topics with P(yes) ≥ 0.5, highest first, at most 3; if none reaches 0.5, the most likely one (`below_threshold: true`). Refused or missing answers count as not answered, not as "no"
- Input: as for enrichment (items with a content record; article text cut to 2,500 words, else the feed summary). Options: `--source`, `--all-items`, `--env-file`, and the paths
- Outputs: `data/topics/cache.jsonl`, the raw responses keyed by input hash (model, question version, article, questions; editing the topic list changes the key); `data/topics/topics.jsonl`, one row per item with `topics` and `probs` (P(yes) for every topic), rebuilt from the cache on every run. Changing the threshold or `max_topics` needs no API calls
- Prints each topic's item count, share and how often it is the main topic, the topics no item got, and the cost of the run

### 3c. Persona labels (decision model)
Gives a decision model the reader's persona and asks, for each article, whether the reader would want *more like this*, feel *neutral* or want to *see less*. These labels train the models; they are not the test.

```sh
uv run python -m pnews.label --dry-run          # show the first request; no API calls, no files written
uv run python -m pnews.label --limit 1          # one request, to check it works and what it costs
uv run python -m pnews.label --per-source 3     # pilot: first 3 selected items of each source
uv run python -m pnews.label                    # every selected item not yet cached
```
- Model: `perplexity/pplx-decider-v1.2` on OpenRouter's decisions API, settings in `config/decisions.yml` (`labels`). One `choice` question per item: more_like_this / neutral / show_less, with a probability for each. About $0.00003 per item
- Question: `prompts/label_question_v1.md`; the reader's persona (`prompts/persona_v2.md`; v1 was written before any labels, v2 revised it after a first pass) is filled into the question's instructions
- Input: the same as topics and enrichment (source, title and article text up to 2,500 words; the feed summary where there is no article text). The reader's rating form shows the same text. Only items collected up to the split's `freeze_at` (`config/split.yml`, `--split-config`) are labelled; later items get labels from the reader only, and the run prints how many it skipped. The per-source cap of 150 is applied when the split is built
- Use: training and validation labels only. Never item features; the test set is scored on the reader's own ratings
- Outputs: `data/labels/cache.jsonl` (raw responses keyed by model, question and persona version, article and question; refused answers are not cached) and `data/labels/persona_labels.jsonl` (`label`, `probs`, `confidence`), rebuilt on every run. Options as for topics: `--source`, `--all-items`, `--env-file`, paths
- Prints the label distribution, the mean probability of the chosen label, per-source counts and the cost

### 3d. Entity validation (after the full entity run)
Answers the midterm feedback "limited validation of entity extraction". The pipeline's own checks (schema, mention in text, aliases) are *verification*; these steps *validate* the entities. Steps 1–2 read v1's entities (`entities.jsonl`); steps 3–4 work on the feed's entities (`entities_fixed.jsonl`, all items), so v1 never changes.
```sh
uv run python -m pnews.audit sample   # 1. draw the expert-check sample; fill in the worksheet by hand
uv run python -m pnews.audit score    #    precision, type accuracy, recall; LLM vs. spaCy on the recall items
uv run python -m pnews.audit spacy    # 2. spaCy NER over all items; LLM–spaCy agreement
uv run python -m pnews.audit boilerplate  # 4. what each boilerplate threshold drops; set boilerplate_min_items
uv run python -m pnews.enrich --limit 0   #    rebuild the feed's entities with the rule (from the cache, no API calls)
uv run python -m pnews.audit rules    # 3. type conflicts, near-duplicate names, high-degree entities for review
uv run python -m pnews.audit apply    #    approved review rows -> config/entity_fixes.yml
uv run python -m pnews.enrich --limit 0   #  rebuild the feed's entities with the fixes
```
- Settings: `config/audit.yml` (seed 626, 50 items, 20 recall items (no word limit: up to the model's 2,500-word input), up to 2 entities per item in the worksheet (seeded; recall items keep all): 371 rows (Dec 12), the 100 review rows that change the most items, spaCy model `en_core_web_sm`, spaCy label mapping, near-duplicate threshold, source groups, boilerplate thresholds to compare)
- `sample` (only v1's items: collected up to `freeze_at` in `config/split.yml`; `spacy` too) writes to `data/audit/`: `entity_worksheet.csv` (one row per judged entity with its context: up to 2 random ones per item, all on recall items; fill in `verdict`: ok / wrong_type / not_entity / wrong_name, and `correct_value`), `missed_entities.csv` (for recall items: entities the LLM missed), `articles.md` (the exact text the LLM saw, with instructions), `sample.json`. Annotated files are never overwritten without `--force`
- `score` → `report/tables/entity_validation.md`: precision, type accuracy and full correctness by entity type and tech vs. non-tech sources; on the recall items, LLM and spaCy precision/recall against the same hand-made gold set (`--partial` scores a half-filled worksheet)
- `spacy` → `report/tables/entity_spacy_agreement.md` (share of LLM entities spaCy also finds and vice versa, by type and source group); spaCy's entities in `data/audit/spacy_entities.jsonl` (git-ignored, regenerated)
- `rules` → `data/audit/entity_review.csv`: the 100 fix candidates (type conflicts, near-duplicates) that change the most items (`affected_items`), plus the 20 highest-degree entities; the table notes how many candidates and item changes were left out. Fill in `action` (near_duplicate: merge / keep; type_conflict: type / type:<type> / keep; high_degree: keep; any row: `merge:<name>` or `merge:<name>:<type>` to merge the row's entity into another one, e.g. `merge:California:location` for Calif, the type making differently typed mentions one entity) → `apply` writes `config/entity_fixes.yml` and `report/tables/entity_rules.md` (distinct entities and items sharing no entity with any other item: raw, after the boilerplate rule, after the review fixes, each rebuilt from the cache, so a rerun gives the same table). Both read the feed's entities, all items
- `boilerplate` (run before `rules`, so the review sees the entities the feed will use) → `report/tables/entity_boilerplate.md`: for each threshold in `boilerplate_thresholds` (2, 3, 5, 10, 20), lines flagged, mentions dropped, links, distinct entities and isolated items, and mentions dropped per source (review fixes left out, so only the rule shows); `data/audit/boilerplate_lines.csv`: every line that causes a drop at the lowest threshold, with the number of items it appears in (`line_items`: from which threshold it counts) and the entities it removes, for the spot-check. The chosen threshold goes in `config/enrich.yml` (`boilerplate_min_items`)

### 3e. Split
Fixes the set of articles and divides each source's articles by publication date: the oldest 60% for training, the next 15% for validation, the newest 25% for testing. Splitting by time means the models are tested on articles newer than any they learned from.

```sh
uv run python -m pnews.split
```
- Settings: `config/split.yml`. Freeze: items collected (`first_seen_at`) up to `freeze_at` (2026-11-28T05:00Z, the end of Nov 27 in New York). Cap: the most recent 150 items of each source by publish time. Then within each source, by publish time: oldest 60% train, next 15% validation, newest 25% test (half-up rounding; train keeps at least one item). Deterministic, no seed; never reads labels
- Output: `data/splits/split_v1.jsonl` (committed): `item_id`, `source_id`, `published_at`, `split`. Table `report/tables/split_v1_stats.md`: items per source and split, plus persona label counts per split (counts only)
- Nov 28: 1,986 frozen items → 1,457 after the cap → train 859, validation 226, test 372

### 3f. Rating form (test items)
A small web form where the reader rates each test article, shown the same text the persona labeller saw and given the same three choices. These ratings are the main test labels.

```sh
uv run streamlit run app/rate.py
```
- Shows the test items of the split, one at a time, in a seeded random order (`config/rating.yml`): source, date, title and the persona labeller's exact text (article cut at 2,500 words), a link to the original, and three buttons: More like this / Neutral / Show less. Never shows persona labels, topics or model outputs
- Each click is saved at once to `data/ratings/ratings.jsonl` (committed): `item_id`, `rating`, `rated_at`, `position`, `seconds_on_item`, `text_hash` (hash of the text shown, the same input the labeller saw), `rater`, `form_version`. Rating an item again adds a row; the last one wins. Stop and continue any time: the form opens at the next unrated item
- Sidebar: progress, "go to item", "next unrated". Rate from the text shown; open the original only if the text isn't enough
- These ratings are the main test labels: never item features, never training data

### Exclusion list
`config/exclude.yml` lists items left out of the graph, training and scoring, with a reason: `report_section_page` (Pew report sections such as Methodology or Acknowledgments, published as feed items) and `duplicate` (the same post on two feeds; the copy outside train is dropped, with `duplicate_of` naming the kept one). Written by hand from titles, sources and text, never from labels or ratings. The split file is not changed; `pnews.graph` and `pnews.agreement` drop these items.

### 3g. Persona–reader agreement
Compares the persona labels with the reader's own ratings on the test articles: how often they agree, and where they differ.

```sh
uv run python -m pnews.agreement
```
- Input: the split, the reader's ratings (last rating per item) and `data/labels/persona_labels.jsonl`; paths from `config/rating.yml` (`--rating-config`, `--labels`, `--out`). Test items on the exclusion list (`--exclude`, default `config/exclude.yml`) are left out, as in model scoring
- Output: `report/tables/persona_reader_agreement.md`: coverage and time per item, 3-class confusion matrix, accuracy and Cohen's κ for 3 classes and for the binary task (more_like_this vs. rest), the persona labels' precision/recall/F1 on the reader's more_like_this (the reference line for models trained on persona labels), counts per source
- Run after rating; it only reads labels for evaluation and writes nothing the models use

### 3h. Embeddings
Turns each article's title and text into a vector of 768 numbers with a pretrained language model, so that articles about similar things get similar vectors. The vectors are the articles' features in every model and decide which articles count as similar.

```sh
uv run python -m pnews.embed
```
- Input: `data/items.jsonl`, `data/content.jsonl`, `config/feeds.yml`; settings in `config/embed.yml` (model `nomic-ai/modernbert-embed-base` at a pinned revision, task prefix `classification: `, `max_input_words: 2500`, batch size, device)
- Text per item: title, a blank line, then the article text (feed summary where there is none) cut at 2,500 words, the same cut as the persona labeller. The source name is left out
- Embeds every item (the split chooses later which ones the models use). Runs on the Apple GPU (`mps`) when available; about 10 minutes for ~2,000 items on an M4. The model (~600 MB) is downloaded once by Hugging Face
- Rerunning embeds only new or changed items; changing the model, revision, prefix, word limit or normalization re-embeds all. `--limit N` for a trial run (it rewrites the store with only those items)
- Outputs (git-ignored, rebuildable): `data/embeddings/emb_v1.npy` (768-d unit vectors, float32), `emb_v1_ids.json` (row order: `item_id`, text hash), `emb_v1_meta.json` (settings, device, text sources, items over the model's token limit)

### 4. Graph
Builds the graph the models learn on: articles, sources, entities and topics as nodes, linked by `from`, `mentions`, `about` and `similar` edges. It also writes the graph's statistics and figures.

```sh
uv run python -m pnews.graph
```
- Run after `pnews.split`, `pnews.topics` and `pnews.embed`
- Input paths: `--items`, `--entities`, `--feeds`, else `items_file`, `entities_file`, `feeds_file` in the graph config (set by `run_all.py` for its rerun; `pnews.train` builds the graph from the same config), else the defaults below
- Input: `data/items.jsonl`, `data/enrichment/entities.jsonl`, `config/feeds.yml`, the split (`split_file`), `data/topics/topics.jsonl` and the embeddings; settings in `config/graph.yml` (version, layout seed, `min_entity_items`, `max_entity_share`, `similar.k`, `similar.min_cosine`)
- Items: the split's items minus the exclusion list (`exclude_file` = `config/exclude.yml`; v1: 1,457 − 18 = 1,439), train, validation and test in one graph (transductive), with `train_mask` / `val_mask` / `test_mask` on the item nodes. No labels or ratings are read
- Nodes: items, sources, entities (mentioned by at least `min_entity_items` = 2 items; `max_entity_share` drops hub entities above that share of items, null keeps them), topics (the 29 of `config/topics.yml`)
- Edges: `item -from-> source`, `item -mentions-> entity`, `item -about-> topic` (the item's 1–3 topics, `edge_weight` = topic probability), `item -similar- item` (each item's `k` = 5 nearest items by embedding cosine, kept if cosine ≥ `min_cosine`; `edge_weight` = cosine), plus reverse edges (`rev_from`, `rev_mentions`, `rev_about`; `similar` stored in both directions)
- Node features: item = text embedding (768-d), source = one-hot id, entity = one-hot type, topic = one-hot id; items also carry their publish time
- Outputs: `data/graphs/graph_<version>.pt` (PyG `HeteroData`, git-ignored) and `graph_<version>_nodes.json` (node index -> id, with each item's split); statistics in `report/tables/graph_<version>_stats.md` and `.json` (counts, degrees, items with no other item one hop away per edge type, topic sizes, cosine of the k-th nearest item to choose `min_cosine`); figures `report/figures/graph_<version>_degree.png` (items per entity in widening bins, entities per item) and `graph_<version>_network.png` (items, sources, topics)
- Interactive browsing: `data/graphs/graph_<version>.gexf` (git-ignored) opens in [Gephi](https://gephi.org) or [Gephi Lite](https://gephi.org/gephi-lite/) in the browser. Every node and edge is included. Node attributes: `node_type`, `label` (item title, source, entity or topic name), `source_id`, `entity_type`, `published_at`, `url`, `split`, `degree`; edges carry `relation` (`from`/`mentions`/`about`/`similar`) and `weight` for `about` and `similar`. Nodes come colored by type, sized by degree, with a seeded starting layout
- Deterministic: same inputs and config give the same graph and figures
- v0 (midterm, Nov 8: every enriched item, no topics or embeddings, `min_entity_items` 1) is kept as `graph_v0_*` in `report/`
- More statistics: `notebooks/graph_stats.ipynb` rebuilds the graph with `graph.build_from_config` (same inputs and config, no labels) and adds per-relation densities, degree distributions, components and path lengths, item–item links per relation (entities, topics, `similar`), centrality (degree, betweenness, closeness, eigenvector, PageRank) for all four node types, source homophily per relation with permutation tests, and chi-square tests (source × entity type; entity type × shared by 2+ items, counted before the 2+ filter). Its last cell writes the main tables to `report/tables/graph_<version>_analysis.md`, which the dashboard's Graph page shows. Runs in about 2 minutes. Open it with the project's `.venv` kernel, or run it headless:

  ```bash
  uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace notebooks/graph_stats.ipynb
  ```

### 5. Models (baselines, MLP, GCN, TransformerConv)
Trains every model in `config/models.yml` on the persona labels and picks each one's settings on the validation articles. Only the final run (`--test`) scores the test articles, once, against the reader's ratings.

```sh
uv run python -m pnews.train --check          # inputs only: counts and shapes, no training
uv run python -m pnews.train                  # all models, validation only (tuning)
uv run python -m pnews.train --models gcn,mlp # a subset (rewrites the validation table with only these)
uv run python -m pnews.train --test           # final run: also score the test items, once
uv run python -m pnews.train --render         # rewrite the test table from the saved test results
```
- Run after `pnews.graph`'s inputs exist (split, topics, embeddings) and the reader has rated the test items. The graph is rebuilt from `config/graph.yml` on each run (a few seconds), so the models always match the config
- Settings in `config/models.yml`: models and their hyperparameter grids, 5 seeds, shared neural settings (2 layers, up to 300 epochs, early stopping after 30 epochs without a better validation PR-AUC)
- Models: source-only; logistic regression, random forest and gradient-boosted trees on (a) the item embedding and (b) embedding + source one-hot + topic multi-hot; label propagation on the `similar` edges; MLP control, GCN and TransformerConv (edge-type embeddings) on one graph of all four node types (`src/pnews/models/`)
- Labels: persona labels train (train items) and tune (validation items); binary, more_like_this vs. rest. Each run's decision threshold is tuned on validation for F1; each model's grid point is chosen by mean validation PR-AUC over seeds. Without `--test`, nothing is scored on test
- `--test` scores the selected grid point of every model on the test items against the reader's ratings (main result) and the persona labels (secondary), mean ± std over seeds, as two tables with the same metrics (F1, PR-AUC, precision, recall, κ); the reader table has a reference row with the persona labels' own score against the reader. It refuses to overwrite existing test results (`--force`, or a new `version` in the config)
- Outputs: `data/results/<version>/runs.jsonl` (every run: params, seed, validation metrics, epochs, seconds), `predictions.jsonl` (selected grid points: score and prediction per validation item, and per test item with `--test`), `meta.json` (time, git commit, graph version); `report/tables/<version>_validation.md`; with `--test`, `report/tables/<version>.md` and `.json`
- `--render` rewrites `report/tables/<version>.md` from the saved `.json` and `runs.jsonl` (no training; the test split is not scored again), e.g. after a change to the table layout
- Runs on the CPU, with seeds from the config and deterministic algorithms where PyTorch offers them

### 5b. Connected vs. isolated test items
Checks whether the graph models act differently on test articles with few links (no shared entity, or no similar article). It reads the saved predictions; nothing is retrained.

```sh
uv run python -m pnews.sparsity
```
- Run after `pnews.train --test`: reads `data/results/<version>/predictions.jsonl` and trains or scores nothing new (refuses if the run has no test predictions)
- Groups the test items into those that share no entity with another item, or have no `similar` edge, against the rest. Per group: how far the GCN and TransformerConv predictions move from the MLP's (same network, no message passing): mean score difference, mean percentile-rank difference, share of decisions that differ; accuracy against the reader as a footnote (the isolated groups have 1–2 reader positives, too few for F1 or PR-AUC)
- Options: `--models gcn,transformer`, `--reference mlp`, `--config`, `--results`, `--tables`
- Outputs: `report/tables/<version>_sparsity.md` and `.json`

### 5c. Attention explanations (TransformerConv)
Shows what TransformerConv looks at: how much of each test article's attention goes to its source, its entities, its topics and its similar articles.

```sh
uv run python -m pnews.explain
```
- Run after `pnews.train --test`. The final run keeps predictions, not weights, so the selected TransformerConv setting is re-fitted once per seed (about 20 s for 5 seeds, CPU); it stops if the re-fitted scores differ from the saved predictions. Nothing is scored on test again
- Reads each layer's attention (mean over the 4 heads): the share of each test item's attention that goes to its source, entities, topics and `similar` items, against those neighbours' share of its edges (mean ± std over seeds); and 5 example test items chosen by fixed rules (two highest-scored hits, lowest-scored miss, highest-scored false alarm, highest-scored entity-isolated item) with their most-attended neighbours
- Options: `--top N` neighbours per example (default 6), `--config`, `--results`, `--tables`
- Outputs: `report/tables/<version>_attention.md` and `.json`

### 6. Feed app (experimental extension; not part of results_v1)
The experimental extension: a feed of new articles ranked by the models. The reader rates what they like; **Fetch updates** adds new articles, and **Train a new version** builds a new model version from the ratings.

```sh
uv run streamlit run app/feed.py      # the feed: rate what you like; buttons for fetch and train
uv run python -m pnews.feed fetch     # the same jobs from the command line
uv run python -m pnews.feed train
uv run python -m pnews.feed report    # versions, per-window results, interleaving -> report/tables/feed_versions.md
uv run python -m pnews.feed_graph     # the Graph tab's graph for Gephi -> data/feed/graph_feed.gexf
```
- New items (collected after `freeze_at`), ranked by the live versions, in a 2-column grid of same-size cards (read left to right; text area height and summary length in `config/feed.yml`); you rate only what you want (Show less / Neutral / More like this; a selected More like this turns green) and can change a rating in the History tab (same grid, a page at a time, newest first by first rating, so a re-rated card keeps its place; the last label replaces the earlier one). Each tab draws only while open: a rerun that re-sends a few hundred cards stalls the browser. The page never shows which version placed an item. Settings in `config/feed.yml`
- **Fetch updates** (a background job, one at a time; log in `data/feed/fetch.log`): `collect --since 2026`, article text, entities (LLM; the feed reads `entities_fixed.jsonl`, see 3), topics (decision model), embeddings, then a new feed. Never runs the persona labeller. Needs `OPENROUTER_API_KEY`; a few minutes and a few cents
- **Versions** (`data/versions/vN/`: `version.json`, `labels.jsonl`, for v2+ `candidates.md/.json`, committed; `models/` with the fitted model of each seed, git-ignored, push final ones by hand): a version is one fixed model. Its fitted models are saved when it is created and applied to new items: flat models predict from the item's features, graph models run once on the current graph with their weights fixed. Nothing is fitted after creation: if `models/` is missing, scoring stops with an error (restore the folder). v1 is results_v1's random forest on embedding + source + topics (the author's pick: best on the reader's ratings) on the persona labels, created by the first fetch or rebuild; results_v1 kept predictions, not models, so creating v1 fits it once per seed and checks it against results_v1's saved predictions (`v1_predictions` in the config): any difference stops the job and nothing is saved. Label propagation is not a feed candidate (no fitted model to save; it stays in results_v1). **Train a new version** trains v2, v3, ... the v1 way (every model and grid point of `config/models.yml` except label propagation, 5 seeds) on the reader's latest ratings up to the click (the rating form's test ratings and the feed's) plus the persona labels on v1's items the reader hasn't rated, with a reader rating weighing 3 or 10 (grid) against 1; the most recent 20% of the reader's ratings per source is validation, and the best candidate by validation PR-AUC becomes the version. Long (about twice results_v1's run); you can keep rating
- **The feed** (`data/feed/snapshot.json`, git-ignored): the newest version and the previous one interleaved by team draft, with a random discovery item at positions 5, 15, 25, ...; fixed until the next fetch or train; a rated item leaves the feed at once. Under each item a template line from its own data: topics, the most similar item you liked (cosine ≥ 0.75), an entity shared with liked items
- **Graph tab** (`pnews.feed_graph`, pyvis): the feed graph (v1's items and the new items with their sources, topics, entities and `similar` edges), interactive: zoom, drag, hover for details, click a node to show only it and its neighbours (the rest disappears; click a neighbour to move on, empty space to go back). All nodes are circles; items coloured by your latest rating (else new / v1 item), sources, topics and entities each in their own colour. Filters: entities mentioned by at least N items (default 5; graph v1 keeps 2+; sources and topics are not filtered by it), node types, all / new / rated items, similar-item edges (off by default). The layout (seeded spring layout, ~45 s) is computed once per feed snapshot at the end of fetch and train, or on first view, and saved in `data/feed/graph.json` (git-ignored), so filters never move nodes; the tab draws only while open. Nothing in it is read by a model
- **Graph for Gephi** (`uv run python -m pnews.feed_graph`; `--out`, `--config`): writes the saved graph (`data/feed/graph.json`) as `data/feed/graph_feed.gexf` (git-ignored), for [Gephi](https://gephi.org) or [Gephi Lite](https://gephi.org/gephi-lite/). Every node and edge (no filters), the saved layout (y flipped, Gephi's axis points up), the tab's colours and sizes; items coloured by your latest rating at export time. Node attributes: `node_type`, `label`, `source`, `published_at`, `url`, `new`, `rating` (your latest, empty if unrated), `status` (the colour: a rating, `new` or `v1`), `entity_type`, `degree`; edges carry `relation` (`from`/`mentions`/`about`/`similar`), no weights (the saved graph doesn't keep them). Reads saved files only
- **New items left out:** Pew report section pages (title rule) and cross-posts (cosine ≥ 0.99 with an earlier item); items that haven't been through every step yet
- **Ratings and results:** `data/feedback/feedback.jsonl` (one row per item: the latest rating, when it was first rated, the window, the slot that first showed the item in that window and its scores; a re-rating replaces the row but keeps the slot, and a reshuffled feed never moves it) and `data/feedback/shown.jsonl` (items shown, once per window, with each live version's score). Each window (the time a version is the newest) scores the versions shown in it on the ratings made in it, before they become training data; the Versions tab and `report` show items shown, rated and liked per version and for the random slot, and for each window with two live versions the interleaving result: the newest version wins if more of the liked items are its picks, with a two-sided sign test (one reader, so p is indicative). `data/ratings/ratings.jsonl` is only read

### 7. Report figures
Draws the three figures of the report that no pipeline stage draws.

```sh
uv run python report/make_figures.py
```
- Reads `report/tables/results_v1.json` (written by `pnews.train --test`), the feed's rating files through `pnews.feed` and the feed graph's saved layout (`data/feed/graph.json`, git-ignored; the figure is skipped without it); nothing is retrained or rescored
- Outputs: `report/figures/results_v1_prauc.pdf` and `.png` (test PR-AUC of every model, against the reader's ratings and against the persona labels) `report/figures/feed_versions.pdf` and `.png` (share of shown items the reader liked, per feed round, a window in the code, and slot) and `report/figures/feed_graph.pdf` and `.png` (the feed app's Graph tab in its default view, drawn for print: same layout, filters, colours and sizes; names only for sources, topics and entities in 80+ items; Appendix D)
- The report itself is `report/main.tex` (compile it in Overleaf with pdfLaTeX, together with `em626.sty`, `em626.bst`, `references.bib`, `prompt_log.tex` and `figures/`); Figure 1 is TikZ code in `report/figures/pipeline.tex`
