"""Feed app (experimental extension): new items ranked by the live versions; rate what you like.
Run from the repo root:

    uv run streamlit run app/feed.py

Sidebar: "Fetch updates" collects and processes new items (article text, entities, topics,
embeddings) and builds a new feed; "Train a new version" trains the next version on every
rating so far (long; runs in the background). "Refresh" at the top of the feed re-reads it and
your ratings and goes back to the first page; it scores nothing. Ratings go to data/feedback/feedback.jsonl.
The page never shows which version placed an item.
"""

import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from pnews import feed, feed_graph
from pnews.rating import md_escape, safe_url

CONFIG = Path(os.environ.get("PNEWS_FEED_CONFIG", "config/feed.yml"))  # tests point this elsewhere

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
    job_panel()
    snap = snapshot()
    versions = feed.version_dirs(cfg)
    if versions:
        st.caption("Live: " + (" vs. ".join(snap["live"]) if snap else versions[-1].name) +
                   f" · {len(versions)} version{'s' if len(versions) > 1 else ''}")
    else:
        st.caption("No versions yet: the first fetch creates v1.")

# on_change="rerun" lets the Graph tab draw only while it is open (it is the heavy one).
tab_feed, tab_history, tab_graph, tab_versions = st.tabs(["Feed", "History", "Graph", "Versions"], key="tab",
                                                         on_change="rerun")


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


# ---------------------------------------------------------------- feed
with tab_feed:
    if not snap:
        st.info("No feed yet. Click **Fetch updates** in the sidebar (the first run also creates v1).")
    else:
        rated = {r["item_id"] for r in feed.feedback_rows(cfg)}
        unrated = [r["item_id"] for r in snap["order"] if r["item_id"] not in rated]
        size = cfg["page_size"]
        pages = max(1, -(-len(unrated) // size))
        page = min(st.session_state.get("page", 0), pages - 1)
        top = st.columns([4, 1])
        top[0].caption(f"{len(unrated)} unrated items · page {page + 1} of {pages} · feed built {snap['built_at'][:16]} UTC")
        if top[1].button("↻ Refresh", use_container_width=True, help="Show the top unrated items again (nothing is scored)"):
            st.session_state.page = 0
            st.rerun()
        if not unrated:
            st.success("You're through the feed. Fetch updates for new items.")
        shown = unrated[page * size:(page + 1) * size]
        feed.log_shown(cfg, snap, shown)
        grid([(iid, snap["meta"][iid], None) for iid in shown])
        nav = st.columns(2)
        if nav[0].button("← Previous page", disabled=page == 0, use_container_width=True):
            st.session_state.page = page - 1
            st.rerun()
        if nav[1].button("Next page →", disabled=page >= pages - 1, use_container_width=True):
            st.session_state.page = page + 1
            st.rerun()

# ---------------------------------------------------------------- history: change earlier ratings
with tab_history:
    latest = {}
    for r in feed.feedback_rows(cfg):
        latest[r["item_id"]] = r
    if not latest:
        st.info("Items you rate in the feed show up here, newest first. Click another button to change a rating.")
    meta = snap["meta"] if snap else {}
    grid([(r["item_id"], meta[r["item_id"]], r["rating"])
          for r in sorted(latest.values(), key=lambda r: r["rated_at"], reverse=True) if r["item_id"] in meta])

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
        st.info("No feed yet. Click **Fetch updates** in the sidebar.")
        return
    gcfg = cfg["graph"]
    view = feed_graph.load_view(cfg)
    if not view or view["built_at"] != snap["built_at"]:
        job = feed.job_status(cfg)
        if job and job["state"] == "running":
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
    st.markdown(feed.report(cfg).split("\n", 2)[2])
