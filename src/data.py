"""Загрузка исходных parquet и приведение к компактному виду."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import EVENT_TYPES, GROUP, NULL_REGION

EVENT_ENUM = pl.Enum(EVENT_TYPES)


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def prepare_cache(raw_dir: Path, cache_dir: Path) -> None:
    """Перекодирует history/catalog в компактный формат (enum вместо строк, без null в region)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not (cache_dir / "events.parquet").exists():
        (
            pl.scan_parquet(raw_dir / "history.parquet")
            .select(
                pl.col("user_id").cast(pl.Int32),
                pl.col("item_id").cast(pl.Int32),
                pl.col("event_type").cast(pl.Utf8).cast(EVENT_ENUM).alias("event"),
                pl.col("event_time_offset_us").cast(pl.Int64).alias("ts"),
                pl.col("microcat_id").cast(pl.Int32),
                pl.col("location_id").cast(pl.Int32),
                pl.col("region_id").cast(pl.Int32).fill_null(NULL_REGION),
            )
            .sink_parquet(cache_dir / "events.parquet")
        )
    if not (cache_dir / "catalog.parquet").exists():
        (
            pl.scan_parquet(raw_dir / "catalog.parquet")
            .select(
                pl.col("item_id").cast(pl.Int32),
                pl.col("microcat_id").cast(pl.Int32),
                pl.col("location_id").cast(pl.Int32),
                pl.col("region_id").cast(pl.Int32).fill_null(NULL_REGION),
            )
            .sink_parquet(cache_dir / "catalog.parquet")
        )


def load_events(cache_dir: Path) -> pl.LazyFrame:
    return pl.scan_parquet(cache_dir / "events.parquet")


def load_catalog(cache_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(cache_dir / "catalog.parquet")


def load_test_requests(raw_dir: Path, catalog: pl.DataFrame, fname: str = "requests.parquet") -> pl.DataFrame:
    """Тестовые запросы + мета опорного объявления из каталога (группа и локация)."""
    req = pl.read_parquet(raw_dir / fname).select(
        "request_id",
        pl.col("user_id").cast(pl.Int32),
        pl.col("anchor_item_id").cast(pl.Int32),
        pl.col("anchor_view_offset_us").cast(pl.Int64).alias("anchor_ts"),
    )
    return attach_anchor_meta(req, catalog)


def attach_anchor_meta(req: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    meta = catalog.select(
        pl.col("item_id").alias("anchor_item_id"), *GROUP, pl.col("location_id").alias("anchor_location_id")
    )
    return req.join(meta, on="anchor_item_id", how="left")


def item_first_seen(events: pl.LazyFrame, t: int) -> pl.DataFrame:
    """Время первого события по объявлению до t (прокси «возраста» объявления)."""
    return _collect(
        events.filter(pl.col("ts") < t).group_by("item_id").agg(pl.col("ts").min().alias("first_ts"))
    )
