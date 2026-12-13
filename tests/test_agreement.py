"""Tests for pnews.agreement: kappa, binary scores, test-only comparison."""

import math

from pnews import agreement


def test_kappa_known_values():
    assert agreement.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert agreement.cohen_kappa(list("aabb"), list("abab")) == 0.0  # agreement at chance
    # 2x2 table [[20, 5], [10, 15]]: po = 0.7, pe = 0.5 -> 0.4
    y = ["y"] * 25 + ["n"] * 25
    p = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert math.isclose(agreement.cohen_kappa(y, p), 0.4)


def test_binary_scores_collapse_neutral_and_show_less():
    y = ["more_like_this", "more_like_this", "neutral", "show_less"]
    p = ["more_like_this", "neutral", "show_less", "neutral"]
    b = agreement.binary_scores(y, p)
    assert b["accuracy"] == 0.75  # neutral vs. show_less counts as agreement in the binary task
    assert b["precision"] == 1.0 and b["recall"] == 0.5 and math.isclose(b["f1"], 2 / 3)


def test_compare_uses_test_items_and_latest_ratings_only():
    split_rows = [{"item_id": "t1", "source_id": "a", "split": "test"},
                  {"item_id": "t2", "source_id": "b", "split": "test"},
                  {"item_id": "v1", "source_id": "a", "split": "validation"}]
    ratings = {"t1": {"rating": "more_like_this", "seconds_on_item": 2.0},
               "v1": {"rating": "neutral", "seconds_on_item": 9.0}}
    persona = {"t1": "more_like_this", "t2": "neutral", "v1": "show_less"}
    res = agreement.compare(split_rows, ratings, persona)
    assert (res["n_test"], res["n_rated"], res["n_compared"], res["n_rated_outside_test"]) == (2, 1, 1, 1)
    assert res["per_source"]["a"]["reader_pos"] == 1 and "b" not in res["per_source"]
    assert res["seconds_under_3"] == 1
    assert "| reader: more_like_this | 1 | 0 | 0 | 1 |" in agreement.table(res, n_rows=2)


def test_compare_leaves_out_excluded_test_items():
    split_rows = [{"item_id": "t1", "source_id": "a", "split": "test"},
                  {"item_id": "t2", "source_id": "a", "split": "test"}]
    ratings = {"t1": {"rating": "neutral", "seconds_on_item": 5.0}, "t2": {"rating": "show_less", "seconds_on_item": 5.0}}
    persona = {"t1": "neutral", "t2": "neutral"}
    res = agreement.compare(split_rows, ratings, persona, excluded={"t2": "duplicate"})
    assert (res["n_test"], res["n_compared"], res["n_excluded"], res["n_rated_outside_test"]) == (1, 1, 1, 0)
    assert res["accuracy3"] == 1.0
