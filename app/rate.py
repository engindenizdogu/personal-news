"""Rating form for the test items. Run from the repo root:

    uv run streamlit run app/rate.py

Shows one test item at a time (source, title, the text the persona labeller saw) and three
buttons. Every click is saved immediately to data/ratings/ratings.jsonl, so you can stop and
continue later. Persona labels and model outputs are never shown.
"""

import os
import time
from pathlib import Path

import streamlit as st

from pnews import rating

CONFIG = Path(os.environ.get("PNEWS_RATING_CONFIG", "config/rating.yml"))  # tests point this elsewhere

st.set_page_config(page_title="Rate test items", layout="centered")


@st.cache_data
def form_data(config_text: str) -> dict:  # keyed on the config text, so editing it reloads
    cfg = rating.load_config(CONFIG)
    return rating.load_form_data(cfg, Path("config/feeds.yml"), Path("data/items.jsonl"), Path("data/content.jsonl"))


cfg = rating.load_config(CONFIG)
data = form_data(CONFIG.read_text())
queue, items = data["queue"], data["items"]
ratings_path = Path(cfg["ratings_file"])
ratings = rating.load_ratings(ratings_path)
labels = cfg["labels"]

if "pos" not in st.session_state:
    nxt = rating.next_unrated(queue, ratings)
    st.session_state.pos = nxt if nxt is not None else 0
if "shown_at" not in st.session_state:
    st.session_state.shown_at = time.monotonic()


def go(pos: int) -> None:
    st.session_state.pos = pos % len(queue)
    st.session_state.shown_at = time.monotonic()


def rate(label: str) -> None:
    pos = st.session_state.pos
    item_id = queue[pos]
    rating.record(ratings_path, cfg, item_id, label, pos, time.monotonic() - st.session_state.shown_at,
                  items[item_id]["hash"])
    nxt = rating.next_unrated(queue, rating.load_ratings(ratings_path), pos + 1)
    go(nxt if nxt is not None else pos)


# ---------------------------------------------------------------- sidebar: progress and navigation
done = sum(1 for i in queue if i in ratings)
with st.sidebar:
    st.header("Progress")
    st.progress(done / len(queue), text=f"{done} of {len(queue)} rated")
    if done == len(queue):
        st.success("All test items are rated. Thank you!")
    jump = st.number_input("Go to item", min_value=1, max_value=len(queue), value=st.session_state.pos + 1, step=1)
    if jump - 1 != st.session_state.pos:
        go(int(jump) - 1)
        st.rerun()
    nxt = rating.next_unrated(queue, ratings, st.session_state.pos)
    st.button("Next unrated", on_click=go, args=(nxt if nxt is not None else st.session_state.pos,),
              disabled=nxt is None, use_container_width=True)
    st.caption("Rate from the text shown here: it is what the persona saw. Open the original only if the text "
               "really isn't enough.")

# ---------------------------------------------------------------- the item
pos = st.session_state.pos
item_id = queue[pos]
it = items[item_id]
st.caption(f"Item {pos + 1} of {len(queue)} · {it['source']} · {it['published']}")
st.subheader(it["title"])
prev = ratings.get(item_id)
if prev:
    st.info(f"You rated this **{labels[prev['rating']]}**. Click a button to change it.")

cols = st.columns(len(labels))
for col, (key, text) in zip(cols, labels.items()):
    col.button(text, key=f"rate_{key}", on_click=rate, args=(key,), use_container_width=True,
               type="primary" if prev and prev["rating"] == key else "secondary")

with st.container(height=480):
    if it["text_source"] != "article":
        st.caption("No article text could be fetched for this item; showing the feed summary.")
    st.markdown(rating.md_escape(it["text"]).replace("\n", "\n\n") or "_(no text)_")
    if it["truncated"]:
        st.caption(f"Cut at {it['words']} words, as for the persona labeller.")
if it["url"]:
    st.markdown(f"[Open the original]({it['url']})")

nav = st.columns(2)
nav[0].button("← Previous", on_click=go, args=(pos - 1,), use_container_width=True)
nav[1].button("Skip →", on_click=go, args=(pos + 1,), use_container_width=True)
