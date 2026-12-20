"""Предсказание сохранёнными моделями без переобучения.

    python -m src.predict --data-dir data                        # пересчитать ответ и сверить с output/answer.csv
    python -m src.predict --data-dir data --requests other.parquet --out output/answer_other.csv

Ответ для запроса не зависит от того, какие ещё запросы обрабатываются вместе с ним,
поэтому для общих запросов файлы обязаны совпасть построчно - это проверяется.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from .data import load_catalog, load_events, load_test_requests, prepare_cache
from .inference import Bundle, predict_requests


def compare_answers(reference: Path, other: Path) -> int:
    """Число запросов, для которых списки рекомендаций в двух файлах различаются."""
    a = pl.read_csv(reference, schema_overrides={"item_ids": pl.Utf8})
    b = pl.read_csv(other, schema_overrides={"item_ids": pl.Utf8})
    j = a.join(b, on="request_id", how="inner", suffix="_other")
    diff = j.filter(pl.col("item_ids").fill_null("") != pl.col("item_ids_other").fill_null("")).height
    print(f"сверка с {reference}: общих запросов {j.height}, расхождений {diff}")
    return diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    ap.add_argument("--model-dir", type=Path, default=Path("output/model"))
    ap.add_argument("--requests", default="requests.parquet", help="файл запросов внутри --data-dir")
    ap.add_argument("--out", type=Path, default=Path("output/answer_check.csv"))
    args = ap.parse_args()

    t0 = time.time()
    prepare_cache(args.data_dir, args.cache_dir)
    events, catalog = load_events(args.cache_dir), load_catalog(args.cache_dir)
    bundle = Bundle.load(args.model_dir)
    req = load_test_requests(args.data_dir, catalog, args.requests)
    print(f"запросов: {req.height}; модели: {[m.name for m in bundle.models]}; веса {bundle.weights}")
    out = predict_requests(events, catalog, req, bundle, args.out,
                           log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True))
    print(f"готово: {args.out}, строк {out.height}, пустых {(out['item_ids'] == '').sum()}")
    reference = args.model_dir.parent / "answer.csv"
    if reference.exists() and args.out.resolve() != reference.resolve():
        compare_answers(reference, args.out)


if __name__ == "__main__":
    main()
