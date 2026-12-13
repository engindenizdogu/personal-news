"""Feed app (experimental extension): new items ranked by the live versions; rate what you like.
Run from the repo root:

    uv run streamlit run app/feed.py

Sidebar: "Fetch updates" collects and processes new items (article text, entities, topics,
embeddings) and builds a new feed; "Train a new version" trains the next version on every
rating so far (long; runs in the background). A rated item leaves the feed at once; the order
changes only after a fetch or train. Ratings go to data/feedback/feedback.jsonl; History
lists them newest first, a page at a time, to change a rating. Each tab draws only while open.
The page never shows which version placed an item.

Read-only when PNEWS_READ_ONLY=1 (set by run_all.py, the submission's dashboard): a Summary tab first
(what the app is, the versions, v2 vs. v1), a "v1 vs. v2 models" tab last (each version's models as
trained and scored, the report's Table 6), no rating buttons, no Fetch or Train, and nothing is
written (not even the shown-items log).
"""

import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from pnews import feed, feed_graph
from pnews.rating import md_escape, safe_url

CONFIG = Path(os.environ.get("PNEWS_FEED_CONFIG", "config/feed.yml"))  # tests point this elsewhere
READ_ONLY = os.environ.get("PNEWS_READ_ONLY") == "1"
NO_SNAPSHOT = "No feed snapshot: data/feed/ (not in git) comes with the submission's data files."

st.set_page_config(page_title="personal-news feed", layout="wide")
cfg = feed.load_config(CONFIG)
labels = cfg["labels"]  # buttons, left to right
# A selected "More like this" is green (button keys end in "_rate_<label>", see card()).
st.markdown("""<style>
[class*="_rate_more_like_this"] button[data-testid="stBaseButton-primary"] {
  background-color: #2e7d32; border-color: #2e7d32; color: #fff; }
[class*="_rate_more_like_this"] button[data-testid="stBaseButton-primary"]:hover {
  background-color: #1b5e20; border-color: #1b5e20; color: #fff; }
</style>""", unsafe_allow_html=True)


def snapshot() -> dict | None:
    return feed.load_snapshot(cfg)


def rate(item_id: str, label: str) -> None:
    feed.record_rating(cfg, snapshot(), item_id, label)


def start(kind: str) -> None:
    try:
        feed.start_job(cfg, kind)
    except RuntimeError as exc:
        st.session_state.job_error = str(exc)


# ---------------------------------------------------------------- sidebar: jobs and versions
@st.fragment(run_every=3)
def job_panel() -> None:
    job = feed.job_status(cfg)
    running = bool(job and job["state"] == "running")
    st.button("Fetch updates", on_click=start, args=("fetch",), disabled=running, use_container_width=True,
              help="Collect new items, fetch their text, extract entities and topics (LLM, a few cents), "
                   "embed them, then score them. Takes a few minutes.")
    st.button("Train a new version", on_click=start, args=("train",), disabled=running, use_container_width=True,
              help="Trains the next version on all your ratings so far: every model and grid point, 5 seeds. "
                   "Can take an hour; you can keep rating.")
    if st.session_state.pop("job_error", None):
        st.warning("A job is already running.")
    if job:
        log = Path(job["log"])
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:] if log.exists() else []
        step = next((l[3:] for l in reversed(tail) if l.startswith("== ")), None)
        if running:
            st.info(f"Running: {job['kind']}" + (f" · {step}" if step else "") + f" (since {job['started_at'][11:16]} UTC)")
        elif job["state"] == "finished" and job.get("exit_code") == 0:
            st.success(f"Last {job['kind']} finished at {job['finished_at'][11:16]} UTC")
        else:
            st.error(f"Last {job['kind']} {'failed' if job['state'] == 'finished' else 'stopped'}; see {log}")
        with st.expander("Log"):
            st.code("\n".join(tail) or "(empty)")
        # When a job ends, reload the whole page once so the new feed shows.
        if st.session_state.get("job_running") and not running:
            st.session_state.job_running = False
            st.rerun(scope="app")
        st.session_state.job_running = running


with st.sidebar:
    st.header("Feed")
    if READ_ONLY:
        st.caption("Read-only copy: rating, Fetch and Train are off, so the feed stays as the author left it.")
    else:
        job_panel()
    snap = snapshot()
    versions = feed.version_dirs(cfg)
    if versions:
        st.caption("Live: " + (" vs. ".join(snap["live"]) if snap else versions[-1].name) +
                   f" · {len(versions)} version{'s' if len(versions) > 1 else ''}")
    else:
        st.caption("No versions yet: the first fetch creates v1.")

# on_change="rerun" lets each tab draw only while it is open (see the note above the Feed tab).
# Read-only (the submission's dashboard) adds a Summary tab first, for readers new to the project,
# and the two model families side by side last.
tabs = st.tabs((["Summary"] if READ_ONLY else []) + ["Feed", "History", "Graph", "Versions"] +
               (["v1 vs. v2 models"] if READ_ONLY else []), key="tab", on_change="rerun")
tab_feed, tab_history, tab_graph, tab_versions = tabs[int(READ_ONLY):int(READ_ONLY) + 4]


def families() -> dict | None:
    """v1's models (results_v1: test scores against the reader and the persona) next to the newest
    retrained version's (its candidates: validation scores against the reader), each model at the
    reader weight with the best validation PR-AUC (ties: the first, as in the version's selection)."""
    later = [d for d in versions if (d / "candidates.json").exists()]
    path = Path(cfg["results_v1"])
    if not later or not path.exists():
        return None
    d = later[-1]
    best = {}
    for c in json.loads((d / "candidates.json").read_text(encoding="utf-8")):
        if c["model"] not in best or c["pr_auc"][0] > best[c["model"]]["pr_auc"][0]:
            best[c["model"]] = c
    return {"version": d.name, "v1": json.loads(path.read_text(encoding="utf-8"))["models"], "new": best,
            "validation": feed.load_version(d)["label_counts"].get("reader_validation", {})}


def families_summary(f: dict) -> str:
    v, common = f["version"], [m for m in f["new"] if m in f["v1"]]
    up = sum(f["new"][m]["pr_auc"][0] > f["v1"][m]["test"]["reader"]["pr_auc"][0] for m in common)
    top = lambda d: max(d, key=lambda m: d[m])  # noqa: E731
    a = {m: f["v1"][m]["test"]["reader"]["pr_auc"][0] for m in f["v1"]}
    b = {m: f["new"][m]["pr_auc"][0] for m in f["new"]}
    return (f"**The two model families** (the *v1 vs. v2 models* tab). Both versions trained the same models (label propagation only in v1): v1's learned "
            f"from the persona labels and were scored on the reader's test ratings; {v}'s learned from the reader's ratings "
            f"and the persona labels and were scored on {v}'s validation ratings, the reader's newest. "
            + ("Every" if up == len(common) else f"{up} of {len(common)}") +
            f" {v} model scores higher than its v1 version: best PR-AUC {b[top(b)]:.3f} (`{top(b)}`) against "
            f"{a[top(a)]:.3f} (`{top(a)}`). The sets differ and {v}'s scores are optimistic (the same ratings chose its "
            "settings), so the feed's interleaved window above is the comparison on equal terms.")


def families_tab(f: dict) -> None:
    v, val = f["version"], f["validation"]
    fmt = lambda ms: f"{ms[0]:.3f} ± {ms[1]:.3f}"  # noqa: E731
    rows = []
    for m, r in f["v1"].items():
        n = f["new"].get(m)
        rows.append(f"| {m} | {fmt(r['test']['reader']['pr_auc'])} | {fmt(n['pr_auc']) if n else '—'} | "
                    f"{fmt(r['test']['persona']['pr_auc'])} | {fmt(r['test']['reader']['f1'])} | "
                    f"{fmt(n['f1']) if n else '—'} | {fmt(r['test']['persona']['f1'])} | {n['reader_weight'] if n else '—'} |")
    st.markdown(
        f"Each version's models as they were trained and scored (the report's Table 6). **v1**: trained on the persona "
        f"labels, scored on the reader's 364 test ratings, and against the persona labels on the same items. **{v}**: "
        f"trained on the reader's ratings (the test ratings included) and the persona labels, scored on {v}'s "
        f"validation set, the reader's {val.get('items', 0)} newest ratings ({val.get('more_like_this', 0)} more like "
        f"this), at the reader weight with the best validation PR-AUC. {v} has no untouched test set, and its scores "
        "are optimistic: the same ratings chose its settings and F1 threshold. Label propagation was not a candidate "
        "(no fitted model to save). Mean ± std over 5 seeds.\n\n"
        f"| model | PR-AUC v1, reader | PR-AUC {v}, reader | PR-AUC v1, persona | F1 v1, reader | F1 {v}, reader | "
        f"F1 v1, persona | {v} reader weight |\n|---|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows))
    st.caption(f"`{cfg['results_v1']}` and `{Path(cfg['versions_dir']) / v / 'candidates.json'}`")


# ---------------------------------------------------------------- summary (read-only only)
def summary_tab() -> None:
    st.markdown("""
The feed app is the project's **experimental extension**, kept apart from the course result (results_v1). It is the
product view: articles collected after the freeze, ranked by the current model versions. The reader rates what they want
to, and those ratings train the next version.

**How it works.**
- **Fetch** collects new articles and processes them as in v1 (text, entities, topics, embeddings). New articles get no
  persona labels: from v2 on, the labels come from the reader.
- The feed **interleaves** the picks of the two newest versions (team draft: at every depth of the feed both have placed
  the same number of articles), with one random article in every 10 positions (discovery: positions 5, 15, 25, ...).
  The page never shows which version placed an article.
- **Train** creates the next version the v1 way (every v1 model but label propagation, which has no fitted model to
  save; every setting and seed) and adds a weight for reader ratings against persona labels; the candidate with the best score on the reader's validation ratings becomes the version. A
  version is one fixed model.
""")
    lines = []
    for v in (feed.load_version(d) for d in versions):
        c = v["label_counts"]
        n = lambda k: c.get(k, {}).get("items", 0)  # noqa: E731
        reader, persona = n("reader_train") + n("reader_validation"), n("persona_train") + n("persona_validation")
        data = (f"{reader} reader ratings and {persona} persona labels, a reader rating weighing {v['reader_weight']}"
                if reader else f"{persona} persona labels only")
        lines.append(f"- **{v['version']}** ({v['cutoff'][:10]}): `{v['model']}`, trained on {data}. Chosen: {v['selection']}.")
    if lines:
        st.markdown("**The versions.**\n" + "\n".join(lines))
    results = feed.window_results(cfg)
    duels = feed.interleaving(results)
    out = []
    for d in duels:
        rand = next((r for r in results if r["window"] == d["window"] and r["slot"] == "random"), None)
        verdict = f"{d['winner']} wins" if d["winner"] != "tie" else "a tie"
        out.append(f"- **Window {d['window']}** (the ratings made while {d['window']} was the newest): the reader liked "
                   f"{d['liked'][0]} of the {d['shown'][0]} articles {d['newest']} placed and {d['liked'][1]} of the "
                   f"{d['shown'][1]} {d['previous']} placed: {verdict} (sign test p = {d['sign_test_p']:.3f})."
                   + (f" Random discovery articles: {rand['liked']} liked of {rand['shown']}." if rand else ""))
    st.markdown("**Results.**\n" + ("\n".join(out) if out else "- No window with two live versions yet.") +
                "\n\nOne reader, one rating session per window and small numbers, so the comparison is indicative. A "
                "version trained on the reader's own ratings is expected to beat one trained on the persona.")
    fam = families()
    if fam:
        st.markdown(families_summary(fam))
    st.markdown("**Tabs.** *Feed*: the unrated new articles as the reader left them. *History*: the articles the reader "
                "rated, newest first, with the rating. *Graph*: the feed's graph (v1's articles plus the new ones). "
                "*Versions*: every version and the results per window in full. *v1 vs. v2 models*: "
                "each version's models as trained and scored, model by model. " +
                "This copy is read-only: nothing can be rated, fetched or trained, and nothing is written.")


if READ_ONLY and tabs[0].open:
    with tabs[0]:
        summary_tab()


def card(item_id: str, meta: dict, current: str | None = None) -> None:
    with st.container(border=True):
        # Fixed-height text area so every card is the same size; longer text scrolls inside it.
        with st.container(height=cfg.get("card_text_height", 270), border=False):
            st.caption(f"{meta['source']} · {meta['published']}")
            url = safe_url(meta.get("url"))
            title = md_escape(meta["title"])
            st.markdown(f"**[{title}]({url})**" if url else f"**{title}**")
            if meta.get("summary"):
                n = cfg.get("card_summary_chars", 240)
                st.markdown(md_escape(meta["summary"][:n].rstrip()) + ("…" if len(meta["summary"]) > n else ""))
            if meta.get("context"):
                st.caption(md_escape(meta["context"]))
        with st.expander("Full text"):
            if meta["text_source"] != "article":
                st.caption("No article text could be fetched; this is the feed summary.")
            st.markdown(md_escape(meta["text"]).replace("\n", "\n\n") or "_(no text)_")
        if READ_ONLY:
            if current:
                st.caption(f"The reader's rating: **{labels[current]}**")
            return
        cols = st.columns(len(labels))
        for col, (key, text) in zip(cols, labels.items()):
            col.button(text, key=f"{item_id}_{current}_rate_{key}", on_click=rate, args=(item_id, key),
                       use_container_width=True, type="primary" if current == key else "secondary")


def grid(cards: list[tuple[str, dict, str | None]]) -> None:
    """Cards in a 2-column grid, read left to right, then down."""
    for row in range(0, len(cards), 2):
        for col, (iid, meta, current) in zip(st.columns(2), cards[row:row + 2]):
            with col:
                card(iid, meta, current)


def page_of(key: str, n: int) -> tuple[int, int]:
    """The current page (0-based, kept in session state under key) and the page count for n items."""
    pages = max(1, -(-n // cfg["page_size"]))
    return min(st.session_state.get(key, 0), pages - 1), pages


def page_nav(key: str, page: int, pages: int) -> None:
    nav = st.columns(2)
    if nav[0].button("← Previous page", key=f"{key}_prev", disabled=page == 0, use_container_width=True):
        st.session_state[key] = page - 1
        st.rerun()
    if nav[1].button("Next page →", key=f"{key}_next", disabled=page >= pages - 1, use_container_width=True):
        st.session_state[key] = page + 1
        st.rerun()


# Every tab draws only while open (on_change="rerun" above): each card carries its full text, and
# a rerun that re-sends a few hundred of them (History grows with every rating) stalls the browser,
# so the tab being opened never appears. Feed and History show one page of cards at a time.
# ---------------------------------------------------------------- feed
def feed_tab() -> None:
    if not snap:
        st.info(NO_SNAPSHOT if READ_ONLY else "No feed yet. Click **Fetch updates** in the sidebar (the first run also creates v1).")
        return
    rated = {r["item_id"] for r in feed.feedback_rows(cfg)}
    unrated = [r["item_id"] for r in snap["order"] if r["item_id"] not in rated]
    size = cfg["page_size"]
    page, pages = page_of("page", len(unrated))
    st.caption(f"{len(unrated)} unrated items · page {page + 1} of {pages} · feed built {snap['built_at'][:16]} UTC")
    if not unrated:
        st.success("You're through the feed. Fetch updates for new items.")
    shown = unrated[page * size:(page + 1) * size]
    if not READ_ONLY:
        feed.log_shown(cfg, snap, shown)
    grid([(iid, snap["meta"][iid], None) for iid in shown])
    page_nav("page", page, pages)


with tab_feed:
    if tab_feed.open:
        feed_tab()


# ---------------------------------------------------------------- history: change earlier ratings
def history_tab() -> None:
    latest = {}
    for r in feed.feedback_rows(cfg):
        latest[r["item_id"]] = r
    meta = snap["meta"] if snap else {}
    # Newest first by first rating, so a re-rated card keeps its place on its page.
    rows = [r for r in sorted(latest.values(), key=lambda r: r.get("first_rated_at", r["rated_at"]), reverse=True)
            if r["item_id"] in meta]
    if not rows:
        st.info("Items you rate in the feed show up here, newest first. Click another button to change a rating.")
        return
    size = cfg["page_size"]
    page, pages = page_of("history_page", len(rows))
    st.caption(f"{len(rows)} rated items, newest first · page {page + 1} of {pages}")
    grid([(r["item_id"], meta[r["item_id"]], r["rating"]) for r in rows[page * size:(page + 1) * size]])
    page_nav("history_page", page, pages)


with tab_history:
    if tab_history.open:
        history_tab()

# ---------------------------------------------------------------- graph
TYPE_NAMES = {"item": "Items", "source": "Sources", "topic": "Topics", "entity": "Entities"}
ITEM_SCOPES = {"all": "All items", "new": "New items", "rated": "Items you rated"}


def legend() -> str:
    dot = lambda color, text, shape="●": f"<span style='color:{color}'>{shape}</span> {text}"
    parts = [dot(feed_graph.ITEM_COLORS[k], t) for k, t in feed_graph.ITEM_LEGEND.items()]
    parts += [dot(feed_graph.NODE_COLORS[k], k) for k in ("source", "topic", "entity")]
    return "<small>" + " &nbsp; ".join(parts) + "</small>"


@st.fragment
def graph_tab() -> None:
    if not snap:
        st.info(NO_SNAPSHOT if READ_ONLY else "No feed yet. Click **Fetch updates** in the sidebar.")
        return
    gcfg = cfg["graph"]
    view = feed_graph.load_view(cfg)
    if not view or view["built_at"] != snap["built_at"]:
        job = feed.job_status(cfg)
        if READ_ONLY:  # laying it out would write data/feed/graph.json
            if not view:
                st.info("No graph layout was shipped (data/feed/graph.json).")
                return
            st.caption("The shipped layout is from an earlier feed snapshot.")
        elif job and job["state"] == "running":
            if not view:
                st.info("The graph is laid out at the end of the running job.")
                return
            st.caption("Showing the previous feed's graph; the running job lays out the new one.")
        else:
            with st.spinner("Laying out the graph (about a minute, once per feed)…"):
                view = feed.graph_view(cfg, snap)
    c = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
    min_items = c[0].slider("Entities mentioned by at least … items", 2, 50, gcfg["min_entity_items"],
                            help="Applies to entities only; sources and topics are always shown while selected")
    types = c[1].pills("Show", list(TYPE_NAMES), selection_mode="multi", default=list(TYPE_NAMES),
                       format_func=TYPE_NAMES.get) or []
    scope = c[2].selectbox("Items", list(ITEM_SCOPES), format_func=ITEM_SCOPES.get)
    similar = c[3].toggle("Similar-item edges", value=False, help="Each item linked to its most similar items (7,000+ edges)")
    ratings = {iid: r["rating"] for iid, r in feed.reader_ratings(cfg).items()}
    kept, edges = feed_graph.select(view, ratings, min_entity_items=min_items, types=set(types), similar=similar,
                                    items=scope)
    st.caption(f"{len(kept):,} nodes · {len(edges):,} edges · scroll to zoom, drag to move, hover for details, "
               "click a node to show only it and its neighbours (click empty space to go back)")
    st.markdown(legend(), unsafe_allow_html=True)
    components.html(feed_graph.to_html(view, ratings, kept, edges, height=gcfg["height"],
                                       label_entities=gcfg["label_entities"]), height=gcfg["height"] + 20)


with tab_graph:
    if tab_graph.open:
        graph_tab()

# ---------------------------------------------------------------- versions and results
with tab_versions:
    if tab_versions.open:
        st.markdown(feed.report(cfg).split("\n", 2)[2])

# ---------------------------------------------------------------- the two model families (read-only only)
if READ_ONLY and tabs[-1].open:
    with tabs[-1]:
        fam = families()
        if fam:
            families_tab(fam)
        else:
            st.info("No retrained version yet: the comparison needs a version with candidates.json.")
