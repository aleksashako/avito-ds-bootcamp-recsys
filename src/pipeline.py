"""Полный пайплайн: срезы → кандидаты → признаки → стекинг → CatBoost + LightGBM → answer.csv.

    python -m src.pipeline --data-dir data            # полный прогон: валидация + answer.csv
    python -m src.pipeline --data-dir data --fast     # быстрый эксперимент: только валидация

Схема валидации (повторяет тест, см. README):
- срез t = T - k*24ч, запросы строятся тем же правилом, что и тестовые;
- T-1д - валидация (early stopping, выбор весов ансамбля, метрики), T-2д … - обучение;
- вспомогательная модель «посмотрит в 24ч» для среза t обучается на срезе t-24ч;
- финальные модели переобучаются на всех срезах и предсказывают на момент T.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from .candidates import RRF_WEIGHTS, build_context, generate_all, rrf_merge
from .config import DAY, FEATURES_VERSION, T_CUTOFF, Config, apply_overrides
from .data import load_catalog, load_events, load_test_requests, prepare_cache
from .features import build_features, build_pool, feature_columns, item_stats, request_context, user_location_share
from .metrics import bootstrap_ci, evaluate, per_request_ndcg
from .inference import Bundle, predict_requests
from .ranker import AuxViewModel, CBModel, LGBModel, blend, rank_by_score
from .split import build_targets, make_fold

LOG_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - LOG_T0:7.0f}s] {msg}", flush=True)


def features_hash(cfg: Config) -> str:
    """Ключ кэша срезов: версия кода признаков + параметры, влияющие на кандидатов и признаки."""
    skip = ("thread_count", "n_train_folds", "test_chunk_requests", "infer_chunk_requests", "use_lgb", "use_aux", "aux_rounds")
    d = {k: v for k, v in dataclasses.asdict(cfg).items()
         if not k.startswith(("cb_", "lgb_")) and k not in skip}
    return hashlib.md5(repr((FEATURES_VERSION, sorted(d.items()))).encode()).hexdigest()[:8]


def make_features_for(ctx, sources, tables, cfg: Config, requests_chunk: pl.DataFrame | None = None) -> pl.DataFrame:
    if requests_chunk is not None:  # порция запросов теста: сужаем источники до неё заранее (память)
        ids = requests_chunk.select("request_id")
        sources = {k: v.join(ids, on="request_id", how="semi") for k, v in sources.items()}
    pool = build_pool(sources, cfg.pool_caps)
    items = pl.concat([pool["item_id"], ctx.requests["anchor_item_id"]])
    return build_features(ctx, pool, tables, request_context(ctx), item_stats(ctx, items), user_location_share(ctx))


def sample_for_training(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Только запросы с позитивом в пуле; все позитивы и «просмотренные» + детерминированная доля негативов."""
    pos_req = df.filter(pl.col("label") == 1).select("request_id").unique()
    df = df.join(pos_req, on="request_id", how="semi")
    keep = (pl.struct("request_id", "item_id").hash(seed=cfg.seed) % 10_000) < int(cfg.neg_frac * 10_000)
    return df.filter((pl.col("label") == 1) | (pl.col("label_view") == 1) | keep)


def build_fold(events, catalog, k: int, cfg: Config, cache: Path, train: bool,
               rebuild: bool = False) -> tuple[pl.DataFrame, dict]:
    """Признаки + метки для одного отсечения (кэшируется). Для обучающих срезов — сэмплирование негативов."""
    path, mpath = cache / f"fold{k}_{'train' if train else 'val'}.parquet", cache / f"meta{k}.json"
    if path.exists() and mpath.exists() and not rebuild:
        return pl.read_parquet(path), json.loads(mpath.read_text())

    t = T_CUTOFF - k * DAY
    fold = make_fold(events, catalog, t, cfg)
    log(f"fold {k}: запросов {fold.requests.height}, таргетов {fold.targets.height}")
    ctx = build_context(events, catalog, fold.requests, t, cfg)
    sources, tables = generate_all(ctx, verbose=False)
    m_rrf = evaluate(rrf_merge(sources, RRF_WEIGHTS, cfg.rrf_k), fold.targets, ks=(10, 100))
    df = make_features_for(ctx, sources, tables, cfg)
    # метка ранкера — сообщение; метка вспомогательной модели — просмотр/избранное в [t, t+24ч)
    viewed = events.filter(pl.col("event").is_in(["view", "favorite"])
                           & pl.col("ts").is_between(t, t + cfg.horizon, closed="left")) \
        .select("user_id", "item_id").unique().join(fold.requests.select("user_id").unique().lazy(), on="user_id", how="semi")
    df = (df.join(fold.targets.with_columns(pl.lit(1, pl.Int8).alias("label")), on=["request_id", "item_id"], how="left")
          .join(viewed.collect().with_columns(pl.lit(1, pl.Int8).alias("label_view")), on=["user_id", "item_id"], how="left")
          .with_columns(pl.col("label").fill_null(0), pl.col("label_view").fill_null(0)))
    hits = df.group_by("request_id").agg(pl.col("label").sum().alias("h"))
    n_rel = fold.targets.group_by("request_id").len()
    pool_recall = float(n_rel.join(hits, on="request_id", how="left").fill_null(0)
                        .select((pl.col("h") / pl.col("len")).mean()).item())
    meta = {"t_days": -k, "requests": fold.requests.height, "targets": fold.targets.height,
            "avg_pool_size": df.height / fold.requests.height, "pool_recall": pool_recall,
            "view_label_rate": float(df["label_view"].mean()),
            "rrf_ndcg@10": m_rrf["ndcg@10"], "rrf_recall@100": m_rrf["recall@100"]}
    log(f"fold {k}: пул {df.height:,} строк, recall пула {pool_recall:.4f}, RRF ndcg@10 {m_rrf['ndcg@10']:.4f}")
    if not train:
        # «пессимистичная» версия таргета: все первые сообщения, включая объявления без событий до t
        tg_all = build_targets(events, catalog, fold.requests, t, dataclasses.replace(cfg, target_seen_before_t=False))
        all_req = build_targets(events, catalog, _all_requests(events, catalog, t, cfg), t,
                                dataclasses.replace(cfg, target_seen_before_t=False))
        tg_all = pl.concat([tg_all, all_req]).unique().sort("request_id", "item_id")
        fold.targets.write_parquet(cache / f"targets{k}.parquet")
        tg_all.write_parquet(cache / f"targets_all{k}.parquet")
    df = (sample_for_training(df, cfg) if train else df).sort("request_id", "item_id")
    df.write_parquet(path)
    mpath.write_text(json.dumps(meta))
    return df, meta


def _all_requests(events, catalog, t, cfg):
    from .split import build_requests
    return build_requests(events, catalog, t, cfg)


def fit_models(cfg: Config, train: pl.DataFrame, feats: list[str], val: pl.DataFrame | None,
               iters: dict[str, int] | None, train_dir: Path) -> list:
    """CatBoost (+ LightGBM). С val — early stopping, без val — заданное число итераций."""
    models = [CBModel(cfg, train_dir)] + ([LGBModel(cfg)] if cfg.use_lgb else [])
    for m in models:
        log(f"обучение {m.name} ...")
        m.fit(train, feats, val=val, iterations=None if iters is None else iters[m.name])
    return models


def choose_weights(val_df: pl.DataFrame, scores: dict[str, np.ndarray], targets: pl.DataFrame) -> tuple[dict, list]:
    """Вес CatBoost в смеси — по сетке на валидации (для одной модели — вес 1)."""
    if len(scores) == 1:
        return {next(iter(scores)): 1.0}, []
    grid = []
    for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        weights = {"catboost": w, "lightgbm": round(1 - w, 2)}
        grid.append((w, round(evaluate(blend(val_df, scores, weights), targets, ks=(10,))["ndcg@10"], 5)))
    best_w = max(grid, key=lambda x: (x[1], x[0]))[0]
    return {"catboost": best_w, "lightgbm": round(1 - best_w, 2)}, grid


def add_aux(df: pl.DataFrame, model: AuxViewModel | None, feats: list[str]) -> pl.DataFrame:
    """Признак от вспомогательной модели + его ранг внутри запроса."""
    if model is None:
        return df
    df = df.sort("request_id", "item_id")
    return df.with_columns(pl.Series("aux_view", model.predict(df, feats), dtype=pl.Float32)).with_columns(
        (pl.col("aux_view").rank("average", descending=True).over("request_id") / pl.len().over("request_id"))
        .cast(pl.Float32).alias("rq_aux_view"))


def diagnostics(val_df: pl.DataFrame, recs: pl.DataFrame, targets: pl.DataFrame, targets_all: pl.DataFrame) -> dict:
    """Где потолок: идеальная сортировка нашего пула и качество по типам запросов."""
    oracle = (val_df.select("request_id", "item_id", "label")
              .sort(["request_id", "label", "item_id"], descending=[False, True, False])
              .with_columns(pl.int_range(1, pl.len() + 1).over("request_id").alias("rank")))
    # запрос «с историей»: хотя бы один таргет пользователь уже видел до среза
    hist_req = val_df.filter((pl.col("label") == 1) & (pl.col("ui_views") > 0)).select("request_id").unique() \
        .with_columns(pl.lit(True).alias("target_in_history"))
    per = per_request_ndcg(recs, targets).join(hist_req, on="request_id", how="left") \
        .with_columns(pl.col("target_in_history").fill_null(False))
    seg = per.group_by("target_in_history").agg(pl.len().alias("requests"), pl.col("ndcg").mean().round(4))
    return {
        "oracle_ndcg@10_strict": round(evaluate(oracle, targets, ks=(10,))["ndcg@10"], 4),
        "oracle_ndcg@10_all_targets": round(evaluate(oracle, targets_all, ks=(10,))["ndcg@10"], 4),
        "share_requests_only_unreachable": round(1 - targets["request_id"].n_unique() / targets_all["request_id"].n_unique(), 4),
        "by_segment": {("цель уже видел" if r["target_in_history"] else "цель новая"): {"requests": r["requests"], "ndcg@10": r["ndcg"]}
                       for r in seg.iter_rows(named=True)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--fast", action="store_true",
                    help="быстрый эксперимент: 2 обучающих среза, крупный шаг, только валидация (без теста)")
    ap.add_argument("--rebuild", action="store_true", help="пересчитать признаки срезов, игнорируя кэш")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="переопределить параметр Config, напр. --set covis_days=28 --set pool_caps.pi2i=300")
    args = ap.parse_args()
    cfg = apply_overrides(Config(), args.set)
    if args.fast:
        cfg = dataclasses.replace(cfg, cb_iterations=800, cb_learning_rate=0.15, cb_depth=6, n_train_folds=2)
    print("config overrides:", args.set or "—", "| fast" if args.fast else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cb_dir = args.cache_dir / "catboost_info"

    prepare_cache(args.data_dir, args.cache_dir)
    events, catalog = load_events(args.cache_dir), load_catalog(args.cache_dir)
    fcache = args.cache_dir / f"folds_{features_hash(cfg)}"
    fcache.mkdir(parents=True, exist_ok=True)

    # 1. срезы: k=1 — валидация; k=2..K+1 — обучение ранкера; k=K+2 — только для вспомогательной модели
    val_df, val_meta = build_fold(events, catalog, 1, cfg, fcache, train=False, rebuild=args.rebuild)
    train_ks = list(range(2, 2 + cfg.n_train_folds))
    folds = {k: build_fold(events, catalog, k, cfg, fcache, train=True, rebuild=args.rebuild)[0] for k in train_ks}
    base_feats = feature_columns(val_df)

    # 2. стекинг: aux-модель среза k обучается на срезе k+1 (на сутки раньше)
    aux_models: dict[int, AuxViewModel | None] = {}
    if cfg.use_aux:
        extra_k = train_ks[-1] + 1
        folds_aux = {**folds, extra_k: build_fold(events, catalog, extra_k, cfg, fcache, train=True,
                                                  rebuild=args.rebuild)[0]}
        for k in [1, *train_ks]:
            aux_models[k] = AuxViewModel(cfg).fit(folds_aux[k + 1], base_feats)
        log("aux-модели обучены")
        del folds_aux[extra_k]
    val_df = add_aux(val_df, aux_models.get(1), base_feats)
    train_df = pl.concat([add_aux(folds[k], aux_models.get(k), base_feats) for k in train_ks], how="vertical_relaxed")
    feats = feature_columns(val_df)
    log(f"train: {train_df.height:,} строк, позитивов {int(train_df['label'].sum())}; признаков {len(feats)}")

    # 3. ранкеры с early stopping на T-1д (eval — только запросы с позитивом в пуле)
    val_targets = pl.read_parquet(fcache / "targets1.parquet")
    val_targets_all = pl.read_parquet(fcache / "targets_all1.parquet")
    val_pos = val_df.join(val_df.filter(pl.col("label") == 1).select("request_id").unique(), on="request_id", how="semi")
    models = fit_models(cfg, train_df, feats, val_pos, None, cb_dir)
    scores, res = {}, {}
    for m in models:
        scores[m.name] = m.predict(val_df, feats)
        res[m.name] = evaluate(rank_by_score(val_df, scores[m.name]), val_targets, ks=(10, 100))["ndcg@10"]
        log(f"VALID T-1д {m.name}: ndcg@10={res[m.name]:.4f} (best_iter={m.best_iter})")
        pl.DataFrame({"feature": feats, "importance": m.importance(feats)}).sort("importance", descending=True) \
            .write_csv(args.out_dir / f"feature_importance_{m.name}.csv")
    weights, grid = choose_weights(val_df, scores, val_targets)
    recs_val = blend(val_df, scores, weights)
    m_strict = evaluate(recs_val, val_targets, ks=(10, 100))
    m_all = evaluate(recs_val, val_targets_all, ks=(10, 100))
    ci = bootstrap_ci(per_request_ndcg(recs_val, val_targets)["ndcg"].to_numpy(), seed=cfg.seed)
    log(f"VALID T-1д ансамбль {weights}: ndcg@10={m_strict['ndcg@10']:.4f} (95% CI {ci[0]:.4f}–{ci[1]:.4f}); "
        f"с учётом недостижимых таргетов ndcg@10={m_all['ndcg@10']:.4f}; сетка {grid}")
    diag = diagnostics(val_df, recs_val, val_targets, val_targets_all)
    log("ДИАГНОСТИКА: " + json.dumps(diag, ensure_ascii=False))
    metrics = {"diagnostics_T-1d": diag,
               "valid_T-1d": {"ndcg@10": m_strict["ndcg@10"], "ndcg@10_ci95": ci, "recall@10": m_strict["recall@10"],
                              "recall@100_ranker": m_strict["recall@100"], "requests": m_strict["n_requests"],
                              "ndcg@10_all_targets": m_all["ndcg@10"], "requests_all_targets": m_all["n_requests"],
                              "by_model": res, "weights": weights},
               "candidates_T-1d": val_meta, "best_iterations": {m.name: m.best_iter for m in models},
               "n_features": len(feats), "fast": args.fast, "overrides": args.set}
    if args.fast:
        (args.out_dir / "metrics_fast.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        log("fast-режим: тест не считаем")
        return

    # 4. финальные модели на всех срезах (валидационный — с тем же сэмплированием)
    full = pl.concat([train_df, sample_for_training(val_df, cfg)], how="vertical_relaxed")
    del train_df, val_pos, folds
    finals = fit_models(cfg, full, feats, None, {m.name: m.best_iter for m in models}, cb_dir)
    del full
    # aux-модель для теста обучается на T-1д (тем же сэмплированием, что и для остальных срезов)
    aux_test = AuxViewModel(cfg).fit(sample_for_training(val_df, cfg), base_feats) if cfg.use_aux else None
    del val_df
    bundle = Bundle(cfg, finals, aux_test, feats, base_feats, weights)
    bundle.save(args.out_dir / "model", args.set)

    # 5. предсказание для тестовых запросов
    test = load_test_requests(args.data_dir, catalog)
    out = predict_requests(events, catalog, test, bundle, args.out_dir / "answer.csv", log=log)
    metrics.update({"answer_rows": out.height, "answer_empty": int((out["item_ids"] == "").sum())})
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    log(f"готово: {args.out_dir / 'answer.csv'}\n{json.dumps(metrics, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
