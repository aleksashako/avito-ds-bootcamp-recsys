"""Метрики строго по определениям задания (бинарная релевантность)."""

from __future__ import annotations

import math

import polars as pl


def evaluate(
    recs: pl.DataFrame, targets: pl.DataFrame, ks: tuple[int, ...] = (10, 100), requests: pl.DataFrame | None = None
) -> dict[str, float]:
    """recs: request_id, item_id, rank (с 1); targets: request_id, item_id.

    Усреднение — по запросам с непустым R_q (для пустого NDCG не определён).
    Запросы без рекомендаций получают 0. requests не используется для знаменателя:
    он задаётся множеством запросов из targets.
    """
    n_rel = targets.group_by("request_id").agg(pl.len().alias("n_rel"))
    hits = recs.join(targets.with_columns(pl.lit(1).alias("rel")), on=["request_id", "item_id"], how="inner")
    out: dict[str, float] = {"n_requests": float(n_rel.height)}
    max_k = max(ks)
    # idcg по числу релевантных: префиксные суммы 1/log2(i+1)
    disc = [0.0]
    for i in range(1, max_k + 1):
        disc.append(disc[-1] + 1 / math.log2(i + 1))
    for k in ks:
        h = hits.filter(pl.col("rank") <= k).group_by("request_id").agg(
            pl.len().alias("hits"), (1 / (pl.col("rank") + 1).log(2)).sum().alias("dcg")
        )
        per = n_rel.join(h, on="request_id", how="left").fill_null(0).with_columns(
            pl.col("n_rel").clip(upper_bound=k).replace_strict(list(range(len(disc))), disc, return_dtype=pl.Float64).alias("idcg")
        )
        out[f"ndcg@{k}"] = float((per["dcg"] / per["idcg"]).mean())
        out[f"recall@{k}"] = float((per["hits"] / per["n_rel"]).mean())
    return out


def per_request_ndcg(recs: pl.DataFrame, targets: pl.DataFrame, k: int = 10) -> pl.DataFrame:
    """NDCG@k по каждому запросу из targets (для доверительных интервалов)."""
    disc = [0.0]
    for i in range(1, k + 1):
        disc.append(disc[-1] + 1 / math.log2(i + 1))
    n_rel = targets.group_by("request_id").agg(pl.len().alias("n_rel"))
    h = recs.filter(pl.col("rank") <= k).join(targets, on=["request_id", "item_id"], how="inner") \
        .group_by("request_id").agg((1 / (pl.col("rank") + 1).log(2)).sum().alias("dcg"))
    return n_rel.join(h, on="request_id", how="left").fill_null(0).with_columns(
        (pl.col("dcg") / pl.col("n_rel").clip(upper_bound=k)
         .replace_strict(list(range(k + 1)), disc, return_dtype=pl.Float64)).alias("ndcg")).select("request_id", "ndcg")


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% бутстрэп-интервал для среднего (по запросам)."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
