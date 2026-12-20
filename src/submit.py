"""Запись answer.csv"""

from __future__ import annotations

from pathlib import Path

import polars as pl


def write_answer(recs: pl.DataFrame, requests: pl.DataFrame, path: Path, n: int = 10) -> pl.DataFrame:
    """recs: request_id, item_id, rank. Все запросы попадают в файл, даже с пустым списком айтемов"""
    top = (
        recs.filter(pl.col("rank") <= n)
        .sort("request_id", "rank")
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").cast(pl.Utf8).str.join(" ").alias("item_ids"))
    )
    out = requests.select("request_id").unique().join(top, on="request_id", how="left").with_columns(
        pl.col("item_ids").fill_null("")).sort("request_id")
    assert out.height == requests["request_id"].n_unique()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path)
    return out
