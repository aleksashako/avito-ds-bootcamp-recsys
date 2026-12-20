"""Оценка источников кандидатов на валидационном отсечении + бейзлайн RRF.

    python -m scripts.eval_candidates --data-dir data                 # Recall по источникам, NDCG бейзлайна
    python -m scripts.eval_candidates --data-dir data --predict       # + answer_rrf.csv для теста
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from src.candidates import RRF_WEIGHTS, build_context, generate_all, rrf_merge
from src.config import DAY, T_CUTOFF, Config, apply_overrides
from src.data import load_catalog, load_events, load_test_requests, prepare_cache
from src.features import build_pool
from src.metrics import evaluate
from src.split import make_fold
from src.submit import write_answer

pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
pl.Config.set_float_precision(4)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    ap.add_argument("--fold", type=int, default=1, help="t = T - fold*24ч")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("output/answer_rrf.csv"))
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="переопределить параметр Config, напр. --set covis_days=28 --set pool_caps.pi2i=300")
    args = ap.parse_args()
    cfg = apply_overrides(Config(), args.set)
    print("config overrides:", args.set or "—")

    t0 = time.time()
    prepare_cache(args.data_dir, args.cache_dir)
    events, catalog = load_events(args.cache_dir), load_catalog(args.cache_dir)
    t = T_CUTOFF - args.fold * DAY
    fold = make_fold(events, catalog, t, cfg)
    print(f"fold t=T-{args.fold}d: запросов {fold.requests.height}, пар-таргетов {fold.targets.height} "
          f"[{time.time() - t0:.0f}s]")

    ctx = build_context(events, catalog, fold.requests, t, cfg)
    sources, _ = generate_all(ctx)

    rows = []
    for name, df in sources.items():
        m = evaluate(df, fold.targets, ks=(10, 50, 100, 200))
        sizes = df.group_by("request_id").len()["len"]
        rows.append({"source": name, "avg_size": df.height / fold.requests.height,
                     "req_covered": sizes.len() / fold.requests.height,
                     **{k: v for k, v in m.items() if k != "n_requests"}})
    union = pl.concat([d.select("request_id", "item_id") for d in sources.values()]).unique()
    u = evaluate(union.with_columns(pl.lit(1).alias("rank")), fold.targets, ks=(1,))
    rows.append({"source": "UNION(all)", "avg_size": union.height / fold.requests.height,
                 "req_covered": union["request_id"].n_unique() / fold.requests.height, "recall@200": u["recall@1"]})
    print(pl.DataFrame(rows))

    pool = build_pool(sources, cfg.pool_caps)
    pu = evaluate(pool.select("request_id", "item_id").with_columns(pl.lit(1).alias("rank")), fold.targets, ks=(1,))
    print(f"ПУЛ ранкера (pool_caps): avg_size={pool.height / fold.requests.height:.1f} recall={pu['recall@1']:.4f}")

    merged = rrf_merge(sources, RRF_WEIGHTS, cfg.rrf_k)
    print("RRF бейзлайн:", {k: round(v, 4) for k, v in evaluate(merged, fold.targets, ks=(10, 100, 300)).items()})
    print(f"[валидация {time.time() - t0:.0f}s]")

    if args.predict:
        test = load_test_requests(args.data_dir, catalog)
        ctx = build_context(events, catalog, test, T_CUTOFF, cfg)
        merged = rrf_merge(generate_all(ctx)[0], RRF_WEIGHTS, cfg.rrf_k)
        out = write_answer(merged, test, args.out, cfg.n_recs)
        print(f"answer: {args.out} строк {out.height}, пустых {(out['item_ids'] == '').sum()} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
