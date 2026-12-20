"""Перебор вариантов кандидатогенерации на T-1д: полнота пула и ключевых источников.

    python -m scripts.sweep_candidates --data-dir data
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from src.candidates import build_context, generate_all
from src.config import DAY, T_CUTOFF, Config, apply_overrides
from src.data import load_catalog, load_events, prepare_cache
from src.features import build_pool
from src.metrics import evaluate
from src.split import make_fold

pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_float_precision(4)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_tbl_cols(20)
pl.Config.set_fmt_str_lengths(80)

VARIANTS = {
    # база = лучший вариант прошлого перебора (covis 28д, 10 шагов, 2ч; затравки 7д; расширенные квоты)
    "base": [],
    "lag20_4h": ["covis_max_lag=20", "covis_max_dt=4h"],
    "seeds_14d": ["pi2i_days=14", "pi2i_tau=72h"],
    "caps_big": ["pool_caps.pi2i=400", "pool_caps.covis_anchor=200", "pool_caps.pop_location=200",
                 "pool_caps.trend_location=150", "source_top_k=400"],
    "covis_top_more": ["covis_top_k=300", "source_top_k=400", "pool_caps.pi2i=400"],
}


def recall_at(df: pl.DataFrame, targets: pl.DataFrame, k: int) -> float:
    return evaluate(df.filter(pl.col("rank") <= k), targets, ks=(k,))[f"recall@{k}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    ap.add_argument("--only", nargs="*", help="имена вариантов из VARIANTS")
    args = ap.parse_args()

    prepare_cache(args.data_dir, args.cache_dir)
    events, catalog = load_events(args.cache_dir), load_catalog(args.cache_dir)
    t = T_CUTOFF - DAY
    fold = make_fold(events, catalog, t, Config())  # запросы/таргет не зависят от параметров источников
    rows = []
    for name, sets in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        cfg = apply_overrides(Config(), sets)
        ctx = build_context(events, catalog, fold.requests, t, cfg)
        sources, _ = generate_all(ctx, verbose=False)
        pool = build_pool(sources, cfg.pool_caps)
        pr = evaluate(pool.select("request_id", "item_id").with_columns(pl.lit(1).alias("rank")), fold.targets, ks=(1,))
        rows.append({
            "variant": name, "pool_size": pool.height / fold.requests.height, "pool_recall": pr["recall@1"],
            "pi2i@200": recall_at(sources["pi2i"], fold.targets, 200),
            "pi2i@300": recall_at(sources["pi2i"], fold.targets, 300),
            "covis_anchor@100": recall_at(sources["covis_anchor"], fold.targets, 100),
            "sec": time.time() - t0,
        })
        print(pl.DataFrame(rows[-1:]), flush=True)
    print("\nИТОГ:")
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
