"""Проверка метрик на примерах, посчитанных вручную по формулам из условия."""

import math

import polars as pl

from src.metrics import evaluate, per_request_ndcg


def test_ndcg_and_recall_by_hand():
    targets = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [1, 2, 3]})
    recs = pl.DataFrame({"request_id": ["a", "a", "a", "b"], "item_id": [9, 1, 2, 7], "rank": [1, 2, 3, 1]})
    m = evaluate(recs, targets, ks=(10,))
    ndcg_a = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(m["ndcg@10"], (ndcg_a + 0) / 2)
    assert math.isclose(m["recall@10"], (1 + 0) / 2)
    per = per_request_ndcg(recs, targets).sort("request_id")
    assert math.isclose(per["ndcg"][0], ndcg_a) and per["ndcg"][1] == 0


def test_perfect_ranking_is_one():
    targets = pl.DataFrame({"request_id": ["a"] * 12, "item_id": list(range(12))})
    recs = targets.with_columns(pl.int_range(1, pl.len() + 1).alias("rank"))
    # |R_q| = 12 > k: IDCG считается по min(k, |R_q|) = 10 позициям
    assert math.isclose(evaluate(recs, targets, ks=(10,))["ndcg@10"], 1.0)
