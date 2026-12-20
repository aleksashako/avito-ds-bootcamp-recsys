"""Инференс сохранённых моделей для произвольного набора запросов на момент T (порциями).

Признаки каждого запроса зависят только от него самого и истории, но не от того, какие ещё
запросы в порции. Поэтому ответ для запроса одинаков при любой нарезке на порции, а тяжёлые
общие вычисления (последовательности для co-visitation) делаются один раз на весь набор.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .candidates import RRF_WEIGHTS, build_context, generate_all, rrf_merge
from .config import T_CUTOFF, Config, apply_overrides
from .features import build_features, build_pool, item_stats, request_context, user_location_share
from .ranker import AuxViewModel, CBModel, LGBModel, blend
from .submit import write_answer


@dataclass
class Bundle:
    """Всё, что нужно для предсказания: модели, списки признаков, веса ансамбля, параметры."""

    cfg: Config
    models: list
    aux: AuxViewModel | None
    feats: list[str]
    base_feats: list[str]
    weights: dict[str, float]

    def save(self, path: Path, overrides: list[str] | None) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for m in self.models:
            m.save(path / f"ranker_{m.name}.model")
        if self.aux is not None:
            self.aux.save(path / "aux_view.model")
        meta = {"feats": self.feats, "base_feats": self.base_feats, "weights": self.weights,
                "models": [m.name for m in self.models], "overrides": overrides or []}
        (path / "bundle.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "Bundle":
        meta = json.loads((path / "bundle.json").read_text())
        cfg = apply_overrides(Config(), meta["overrides"])
        loaders = {"catboost": CBModel.load, "lightgbm": LGBModel.load}
        models = [loaders[n](cfg, path / f"ranker_{n}.model") for n in meta["models"]]
        aux = AuxViewModel.load(cfg, path / "aux_view.model") if (path / "aux_view.model").exists() else None
        return cls(cfg, models, aux, meta["feats"], meta["base_feats"], meta["weights"])


def _add_aux(df: pl.DataFrame, aux: AuxViewModel | None, feats: list[str]) -> pl.DataFrame:
    if aux is None:
        return df
    df = df.sort("request_id", "item_id")
    return df.with_columns(pl.Series("aux_view", aux.predict(df, feats), dtype=pl.Float32)).with_columns(
        (pl.col("aux_view").rank("average", descending=True).over("request_id") / pl.len().over("request_id"))
        .cast(pl.Float32).alias("rq_aux_view"))


def predict_requests(events: pl.LazyFrame, catalog: pl.DataFrame, requests: pl.DataFrame, bundle: Bundle,
                     out_path: Path, log=print) -> pl.DataFrame:
    """Top-10 для запросов: порции по infer_chunk_requests (кандидаты и i2i-таблицы),
    внутри — по test_chunk_requests (признаки и скоринг). Общие для среза вычисления — один раз."""
    cfg = bundle.cfg
    req_sorted = requests.sort("user_id", "request_id")
    shared: dict = {}
    out, t0 = [], time.time()
    for i in range(0, req_sorted.height, cfg.infer_chunk_requests):
        chunk = req_sorted.slice(i, cfg.infer_chunk_requests)
        ctx = build_context(events, catalog, chunk, T_CUTOFF, cfg, shared=shared)
        sources, tables = generate_all(ctx, verbose=False)
        req_ctx, u_loc = request_context(ctx), user_location_share(ctx)
        # статистики объявлений — один проход по истории на порцию (набор объявлений источников ⊇ пул)
        items = pl.concat([*(v["item_id"] for v in sources.values()), ctx.requests["anchor_item_id"]])
        it_st = item_stats(ctx, items)
        recs = []
        for j in range(0, chunk.height, cfg.test_chunk_requests):
            ids = chunk.slice(j, cfg.test_chunk_requests).select("request_id")
            src = {k: v.join(ids, on="request_id", how="semi") for k, v in sources.items()}
            pool = build_pool(src, cfg.pool_caps)
            part = build_features(ctx, pool, tables, req_ctx, it_st, u_loc)
            part = _add_aux(part, bundle.aux, bundle.base_feats)
            scores = {m.name: m.predict(part, bundle.feats) for m in bundle.models}
            recs.append(blend(part, scores, bundle.weights).filter(pl.col("rank") <= cfg.n_recs))
        recs = pl.concat(recs).select("request_id", "item_id", pl.col("rank").cast(pl.Int64))
        # если допустимых кандидатов в пуле меньше 10 — добираем по RRF источников
        fill = rrf_merge(sources, RRF_WEIGHTS, cfg.rrf_k).join(recs.select("request_id", "item_id"),
                                                               on=["request_id", "item_id"], how="anti")
        recs = pl.concat([recs, fill.select("request_id", "item_id", (pl.col("rank") + 1000).cast(pl.Int64))])
        out.append(recs.sort("request_id", "rank").with_columns(
            pl.int_range(1, pl.len() + 1).over("request_id").alias("rank")).filter(pl.col("rank") <= cfg.n_recs))
        done = min(i + cfg.infer_chunk_requests, req_sorted.height)
        log(f"инференс: {done}/{req_sorted.height} запросов, {time.time() - t0:.0f}s")
    recs_all = pl.concat(out)
    return write_answer(recs_all, requests, out_path, cfg.n_recs)
