# personal-news

**A news feed that learns which articles I want to read.**

I follow 37 news and blog feeds, and most of what they publish isn't for me. personal-news collects their articles, links them into a graph of shared people, companies, places and topics, and learns which new articles to show me. It learns first from labels a language model wrote from a description of me, then from my own ratings. I built it as my course project for EM 626 AI/ML for Systems at Stevens Institute of Technology, to answer one question. Do the links between articles help predict what I want to read, compared with models that look at each article on its own?

![The feed app, with article cards from different sources, each with Show less, Neutral and More like this buttons](docs/images/feed_app.png)

*The feed app. New articles come ranked by the models, and each card says why it may be relevant, such as its topics or a similar article I liked. I rate what I want to, and my ratings train the next model version.*

**Contents.** [How It Works](#how-it-works) · [What It Looks Like](#what-it-looks-like) · [Results](#results) · [Glossary](#glossary) · [Try It Yourself](#try-it-yourself) · [Working on the Project](#working-on-the-project)

## How It Works
Terms in *italics* are explained in the [glossary](#glossary).

1. **Collect.** I ran the collector once a day, and it saved each new article's title, link and date from the RSS feeds. I stopped on Nov 27, 2026 (the *freeze*), with 1,986 articles, so that every later step works on a fixed set.
2. **Read.** The pipeline downloads each article's page and keeps its main text.
3. **Describe.** An *LLM* lists the *entities* each article mentions, and a *decision model* picks 1 to 3 of 29 topics. Code checks every answer. The output must have the right format, topics must come from the fixed list, and every entity must appear in the article's text. Answers are cached, so nothing is asked twice.
4. **Label.** Rating thousands of articles by hand would take too long, so a decision model reads a written description of me, the *persona*, and labels each article *more like this*, *neutral* or *show less*. These *persona labels* train the models. I rated the test articles myself, and only my ratings are used to test them.
5. **Split.** Within each source, the oldest 60% of articles are for *training*, the next 15% for *validation* and the newest 25% for *testing*.
6. **Build the graph.** Each article is linked to its source, its topics, the entities it mentions and up to five of the articles most similar to it. Each article also carries an *embedding* of its text.
7. **Train and test.** Eleven models learn from the persona labels, five times each with different random *seeds*. They range from simple *baselines* to an *MLP* and two *graph neural networks*, GCN and TransformerConv. Each model's settings are chosen on validation, and the test articles are scored once.
8. **Explain and check.** I looked at where TransformerConv's attention goes, whether the graph helps articles with few links, how often the persona agrees with me, and how accurate the extracted entities are.

This is **v1**, the course result. **v2** comes from the feed app, which shows articles collected after the freeze, ranked by the models. I rated what I saw there, and v2 was retrained with my ratings added and compared with v1 on new articles.

The full write-up is [the report (PDF)](report/edogu_EM626%20Project%20Report.pdf). Scope, timeline and every decision are in [`PROJECT_PLAN.md`](PROJECT_PLAN.md), and the prompts in [`prompts/`](prompts/).

## What It Looks Like

### The Graph
![The feed graph, with thousands of article dots coloured by my rating, with sources, topics and entities as larger labelled dots](report/figures/feed_graph.png)

*Each article is linked to its source, its topics and the people, organizations, products and places it mentions. Articles are coloured by my rating, and only entities in five or more articles are drawn. Tech and AI sources gather in the lower half, and world news, science and the humanities in the upper half. The feed app's Graph tab shows the same graph interactively, so you can zoom, hover for details and click a node to see only its neighbours.*

### The Results Dashboard
![The dashboard's Overview page, with the project's numbers and a pipeline diagram from collecting articles to testing the models](docs/images/dashboard_overview.png)

*`uv run python run_all.py` opens this dashboard with every result, and every page starts with a plain-words summary. In the pipeline diagram, the persona labels (blue) train the models, and only my own ratings (yellow) test them.*

## Results
<p>
  <img src="report/figures/results_v1_prauc.png" width="49%" alt="Test PR-AUC of the 11 v1 models, against my ratings and against the persona labels">
  <img src="report/figures/feed_versions.png" width="49%" alt="Share of shown articles I liked in the feed app, per round, for v1, v2 and random picks">
</p>

**v1 (left).** Every model learned from the persona labels. Against my ratings (blue), none beat the persona labels themselves, so the models were only as good as their teacher. The best was a random forest on the article text, source and topics. GCN did better than the same network without the graph, and against the persona labels (orange) it scored best of all.

**v2 (right).** A little labelling of my own improved the recommendations. In the feed app I rated new articles, and v2 was retrained with those ratings added. In the second round I liked about half of the articles v2 placed and about a quarter of v1's, and both did better than random picks. It is one reader over a short time, so this is a promising sign rather than a significant result.

## Glossary
- **Persona.** A written description of my interests ([`prompts/persona_v2.md`](prompts/persona_v2.md)). A decision model reads it with each article and guesses how I would rate it. Those guesses are the *persona labels*.
- **LLM.** A large language model. Here one lists the entities in each article.
- **Decision model.** A language model that answers a fixed question with a probability for each allowed answer instead of free text, so it can't invent a topic or a label. The project uses two, through OpenRouter's decisions API.
- **Entity.** A person, organization, product or place an article mentions. An entity shared by two articles links them in the graph.
- **Embedding.** A list of 768 numbers a language model computes from an article's title and text. Articles about similar things get similar embeddings, which is how the graph finds similar articles.
- **Training, validation and test.** Training articles teach the models, validation articles choose their settings, and test articles are scored once at the end. The split is by date within each source, so every model is tested on articles newer than any it learned from.
- **Freeze.** Nov 27, 2026, the day I stopped collecting articles for v1.
- **Seed.** The number that fixes a model's random choices. Every model was trained with five seeds, and the results are their average.
- **Baselines.** Models that ignore the links between articles. They are a source-only guess, logistic regression, random forests and gradient-boosted trees. Label propagation, a simple graph method, spreads the training labels to similar articles.
- **MLP.** A plain neural network that sees only each article's own features. It is the graph networks without the graph, so comparing them shows what the graph adds.
- **Graph neural network.** A neural network that also learns from each article's neighbours in the graph. GCN combines its neighbours' features, and TransformerConv learns how much attention each neighbour gets.
- **PR-AUC.** How well a model ranks the articles I wanted above the rest, from 0 to 1. A random order scores about 0.27 here, because about a quarter of the test articles were ones I wanted.
- **F1.** How well a model's yes-or-no picks match my ratings, balancing missed articles against wrong picks.
- **v1 and v2.** v1 is the course result, with models trained on persona labels and tested on my ratings. v2 was trained in the feed app with my ratings added, and the feed compared it with v1 on new articles.

## Try It Yourself
One command, `uv run python run_all.py`, opens a dashboard with every result. From there you can rerun the whole pipeline on your machine and see that the results come out the same. You need no API key or account, and nothing you do in the dashboard changes the project's files. I checked these steps from a fresh clone on Dec 12, 2026.

### Step 1: Install
You need [uv](https://docs.astral.sh/uv/), a Python package manager, and an internet connection for this step.

```sh
git clone https://github.com/engindenizdogu/personal-news.git
cd personal-news
uv sync
```

`uv sync` installs Python 3.12 if needed, creates a private environment in `.venv/` and installs the exact versions the project was built with (PyTorch, PyTorch Geometric, Streamlit, spaCy and its English model, and others). The first time takes a few minutes, and nothing is installed globally.

Optionally, run the tests. There are 189 of them. They use small made-up data, need no network and take under a minute.

```sh
uv run pytest
```

### Step 2: Add the Data Files
The repository holds almost everything, including the collected articles, the cached LLM and decision-model answers, the labels, my ratings, the hand-checked audit files, the configs and the result tables. Four data folders are not in git, either because they hold the publishers' full article text or because they are large derived files. They came with my course submission. If you have them, copy them into `data/`.

| Folder or file | What it is | What needs it |
|---|---|---|
| `data/content.jsonl` (22 MB) | the article text | the pipeline rerun (it stops at once without it) |
| `data/embeddings/` (8 MB) | the text embeddings | the rerun, which otherwise computes them again (downloads a ~600 MB model) |
| `data/results/` (4 MB) | the saved test predictions | the rerun's comparison of predictions |
| `data/feed/` (6 MB) | the feed app's snapshot and graph layout | the feed app page |

If you cloned the public repository, you won't have these files. The dashboard still opens and shows the results, and a page that needs a missing file says which one. The feed app page needs `data/feed/`, and the rerun (Step 4) stops without `data/content.jsonl`.

### Step 3: Open the Dashboard
```sh
uv run python run_all.py
```

This starts a local web server and opens the dashboard in your browser at http://localhost:8501. Leave the terminal open while you use it, and press Ctrl+C there to stop it. Every page opens on a **Summary** tab that explains in plain words what the page shows and what came out, and the other tabs hold the tables and figures. The menu on the left has these pages.

1. **Overview.** What the project is, the main findings, what v1 and v2 are, the pipeline as a diagram, and a glossary.
2. **Pipeline.** Rerun v1 (Step 4).
3. **Data and labels.** The sources, the split, the two kinds of labels (persona labels and my own ratings) and how often they agree.
4. **Graph.** What the graph looks like, with counts, degrees, isolated articles, links per edge type, homophily, centrality and chi-square tests, and two figures.
5. **Model results.** The main result. The first table scores every model against my ratings, and the second against the persona labels the models learned from. Higher PR-AUC and F1 are better, and "± std" is the spread over the five seeds. The *persona labels* row shows how well the labeller itself predicts my ratings, a rough ceiling for models that learn from it.
6. **Explanations.** What TransformerConv pays attention to, and how the graph models behave on articles that share no entities with others.
7. **Entity validation.** How accurate the LLM's entities are, checked by hand and against spaCy, and the clean-up rules.
8. **Feed app: v1 vs. v2.** The feed app as I used it, read-only. Its *v1 vs. v2 models* tab sets the two model families side by side as each was trained and scored (the report's Table 6). v1's models are scored on my test ratings and against the persona labels, and v2's on its own validation ratings.
9. **Configs.** Every config file, with what it sets.

### Step 4: Rerun the Pipeline
Open the **Pipeline** page, go to its **Run** tab and click **Run the pipeline**. The run takes about 8 minutes, and you can keep browsing the other pages meanwhile. While it runs, the tab shows each of the 16 stages with its time and the last lines of the log. The last stage compares every output of the rerun with the one in the repository, ignoring run times, dates and git commit ids since they change on every run. When everything matches, the log ends with *20 of 20 outputs identical to the shipped ones*. An output that is only *close* (numbers within 1e-4) or *differs* is listed above that line, and `data/rerun/comparison.json` has every output's detail and diff.

**What the rerun does.**
- It starts from the saved articles and their text. Collecting and downloading again would give different articles, because the feeds and pages have changed since.
- It rebuilds entities, topics and persona labels from the saved answers (the caches) with the API key withheld, so it costs nothing and cannot call a model.
- It repeats everything after that, including the split, embeddings, graph, training and test scoring, explanations, agreement and the entity checks.
- It writes only to `data/rerun/`, so the results the dashboard shows are never overwritten.
- By default it trains MLP, GCN and TransformerConv, the neural models and the ones the explanation stages need. Tick **All 11 models** to train every model (about 25 minutes, most of it gradient boosting). Tick **Recompute the embeddings** to compute them from scratch instead of reusing the saved ones.

**Stop** ends a run, and the next run starts from scratch.

To run the same thing in the terminal without the dashboard, use `uv run python run_all.py --pipeline`, adding `--all-models` or `--embed` for the two options. [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#run_allpy-in-detail) covers `run_all.py` in detail.

### If Something Goes Wrong
- **"Port 8501 is already in use."** Another app is running there. Use `uv run python run_all.py --port 8502`.
- **The rerun stops with "missing input(s)".** A data file from Step 2 is missing, and the message names it.
- **The browser didn't open.** Go to the URL printed in the terminal (`Dashboard: http://localhost:8501`).

## Working on the Project
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) lists every command the project was built with, one per pipeline stage, with its options, inputs and outputs. The steps that call an LLM or a decision model need an OpenRouter API key in `.env` (the template is `.env.example`), and a full run costs a few cents.

### Repository Layout
| Folder | What it holds |
|---|---|
| `src/pnews/` | the pipeline, one module per stage |
| `app/` | the rating form and the feed app (Streamlit) |
| `run_all.py` | the dashboard and the end-to-end rerun |
| `config/` | the settings of every stage |
| `prompts/` | the LLM and decision-model prompts, versioned |
| `data/` | articles, cached model answers, labels, ratings, graphs and results |
| `notebooks/` | graph statistics |
| `report/` | the report, its figures and tables |
| `tests/` | pytest tests |
| `docs/` | the development guide, the screenshots, and design notes for the full product |
