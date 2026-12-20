"""Эмуляция тестовой постановки на прошлых отсечениях t = T - k*24ч.

Правило построения запросов восстановлено по тесту (scripts/check_requests.py):
для пары (пользователь, группа = microcat × region) опорное объявление — последний
просмотр активного объявления этой группы в окне [t - 6ч, t).
Таргет запроса — объявления той же группы, по которым пользователь впервые написал
в [t, t + 24ч); объявления, по которым он писал до t, и сам anchor исключаются.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .config import GROUP, Config
from .data import _collect


@dataclass
class Fold:
    t: int
    requests: pl.DataFrame  # request_id, user_id, anchor_item_id, anchor_ts, microcat_id, region_id, anchor_location_id
    targets: pl.DataFrame | None  # request_id, item_id (None для теста)


def make_request_id(df: pl.DataFrame) -> pl.Expr:
    return pl.concat_str(
        [pl.lit("r_"), pl.col("user_id").cast(pl.Utf8), pl.lit("_"), pl.col("anchor_item_id").cast(pl.Utf8)]
    )


def build_requests(events: pl.LazyFrame, catalog: pl.DataFrame, t: int, cfg: Config) -> pl.DataFrame:
    """Все кандидаты в запросы на момент t (до фильтра по наличию таргета)."""
    meta = catalog.lazy().select("item_id", *GROUP, pl.col("location_id").alias("anchor_location_id"))
    views = (
        events.filter((pl.col("event") == "view") & pl.col("ts").is_between(t - cfg.request_window, t, closed="left"))
        .select("user_id", "item_id", "ts")
        .join(meta, on="item_id", how="inner")  # anchor всегда активен (в тесте 100% anchor в каталоге)
    )
    req = _collect(
        views.group_by("user_id", *GROUP).agg(
            # при равных ts выбираем детерминированно по item_id
            pl.col("item_id").sort_by(["ts", "item_id"]).last().alias("anchor_item_id"),
            pl.col("ts").max().alias("anchor_ts"),
            pl.col("anchor_location_id").sort_by(["ts", "item_id"]).last(),
        )
    )
    return req.with_columns(make_request_id(req).alias("request_id")).select(
        "request_id", "user_id", "anchor_item_id", "anchor_ts", *GROUP, "anchor_location_id"
    ).sort("request_id")


def build_targets(
    events: pl.LazyFrame, catalog: pl.DataFrame, requests: pl.DataFrame, t: int, cfg: Config
) -> pl.DataFrame:
    """Релевантные объявления для запросов: первые сообщения в [t, t + horizon)."""
    msg_before = events.filter((pl.col("event") == "first_text_message") & (pl.col("ts") < t)).select(
        "user_id", "item_id"
    ).unique()
    future = (
        events.filter(
            (pl.col("event") == "first_text_message") & pl.col("ts").is_between(t, t + cfg.horizon, closed="left")
        )
        .select("user_id", "item_id")
        .unique()
        .join(msg_before, on=["user_id", "item_id"], how="anti")
        .join(catalog.lazy().select("item_id", *GROUP), on="item_id", how="inner")  # активные
    )
    if cfg.target_seen_before_t:
        # объявления, появившиеся после t, в тесте отсутствовали бы в каталоге на момент отсечения
        seen = events.filter(pl.col("ts") < t).select("item_id").unique()
        future = future.join(seen, on="item_id", how="semi")
    tg = _collect(
        requests.lazy()
        .select("request_id", "user_id", "anchor_item_id", *GROUP)
        .join(future, on=["user_id", *GROUP], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
    )
    return tg.sort("request_id", "item_id")


def select_requests(requests: pl.DataFrame, targets: pl.DataFrame, mode: str) -> pl.DataFrame:
    """Отбор запросов так же, как (по нашей гипотезе) отобраны тестовые."""
    if mode == "all":
        return requests
    with_t = requests.join(targets.select("request_id").unique(), on="request_id", how="semi")
    if mode == "with_target":
        return with_t
    if mode == "user_with_target":
        return requests.join(with_t.select("user_id").unique(), on="user_id", how="semi")
    raise ValueError(mode)


def make_fold(events: pl.LazyFrame, catalog: pl.DataFrame, t: int, cfg: Config) -> Fold:
    req = build_requests(events, catalog, t, cfg)
    tg = build_targets(events, catalog, req, t, cfg)
    req = select_requests(req, tg, cfg.request_selection)
    tg = tg.join(req.select("request_id"), on="request_id", how="semi")
    return Fold(t=t, requests=req, targets=tg)
