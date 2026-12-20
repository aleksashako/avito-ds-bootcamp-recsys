"""Источники кандидатов (стадия retrieval).

Каждый источник возвращает таблицу (request_id, item_id, score, rank): ранжирование
внутри источника, уже отфильтрованное по правилам выдачи (та же группа, активное,
не anchor, пользователь ещё не писал). Все признаки считаются только по событиям < t.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from .config import DAY, GROUP, Config

def isum(expr: pl.Expr, scale: float = 1e6) -> pl.Expr:
    """Сумма дробных значений через целые «микроединицы»: результат не зависит от порядка
    строк и числа потоков - иначе многопоточная агрегация даёт разные младшие биты и
    ломает воспроизводимость answer.csv."""
    return (expr * scale).round().cast(pl.Int64).sum() / scale


# веса типов событий для co-visitation (сообщение — самый сильный сигнал интереса)
EVENT_WEIGHT = {"view": 1.0, "favorite": 3.0, "first_text_message": 6.0}
from .data import _collect


@dataclass
class Context:
    """Всё, что считается один раз на отсечение t и переиспользуется источниками."""

    t: int
    cfg: Config
    events: pl.LazyFrame  # все события (фильтр по времени делаем внутри)
    catalog: pl.DataFrame
    requests: pl.DataFrame
    user_items: pl.DataFrame  # взаимодействия пользователей запросов с активными объявлениями
    first_seen: pl.DataFrame  # item_id, first_ts
    # не зависящие от запросов вычисления на момент t (последовательности для co-visitation и т.п.):
    # при предсказании порциями они считаются один раз и переиспользуются
    shared: dict = field(default_factory=dict)

    @property
    def before(self) -> pl.LazyFrame:
        return self.events.filter(pl.col("ts") < self.t)


def build_context(events: pl.LazyFrame, catalog: pl.DataFrame, requests: pl.DataFrame, t: int, cfg: Config,
                  shared: dict | None = None) -> Context:
    shared = {} if shared is None else shared
    before = events.filter(pl.col("ts") < t)
    users = requests.select("user_id").unique().lazy()
    user_items = _collect(
        before.join(users, on="user_id", how="semi")
        .group_by("user_id", "item_id")
        .agg(
            (pl.col("event") == "view").sum().alias("n_views"),
            ((pl.col("event") == "view") & (pl.col("ts") >= t - DAY)).sum().alias("n_views_1d"),
            (pl.col("event") == "favorite").any().alias("is_fav"),
            (pl.col("event") == "first_text_message").any().alias("has_msg"),
            pl.col("ts").max().alias("last_ts"),
            pl.col("ts").min().alias("first_ts"),
        )
        .join(catalog.lazy().select("item_id", *GROUP), on="item_id", how="inner")
    )
    if "first_seen" not in shared:
        shared["first_seen"] = _collect(before.group_by("item_id").agg(pl.col("ts").min().alias("first_ts")))
    return Context(t, cfg, events, catalog, requests, user_items, shared["first_seen"], shared)


# ----------------------------------------------------------------------------- фильтр и ранги
def finalize(cands: pl.DataFrame, ctx: Context, top_k: int | None = None) -> pl.DataFrame:
    """Оставляет только допустимые объявления и проставляет ранг внутри источника."""
    req = ctx.requests.select("request_id", "user_id", "anchor_item_id", *GROUP)
    msg = ctx.user_items.filter("has_msg").select("user_id", "item_id")
    out = (
        cands.lazy()
        .join(req.lazy(), on="request_id", how="inner")
        .join(ctx.catalog.lazy().select("item_id", *[pl.col(c).alias(f"item_{c}") for c in GROUP]), on="item_id")
        .filter(
            (pl.col("item_microcat_id") == pl.col("microcat_id"))
            & (pl.col("item_region_id") == pl.col("region_id"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .join(msg.lazy(), on=["user_id", "item_id"], how="anti")
        .select("request_id", "item_id", "score")
        .unique(["request_id", "item_id"], keep="first")
        # детерминированный порядок: score по убыванию, при равенстве item_id
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("request_id").alias("rank"))
    )
    if top_k is not None:
        out = out.filter(pl.col("rank") <= top_k)
    return _collect(out)


# ----------------------------------------------------------------------------- источники
def source_history(ctx: Context) -> pl.DataFrame:
    """Объявления группы, с которыми пользователь уже взаимодействовал (свежие выше)."""
    c = ctx.requests.select("request_id", "user_id", *GROUP).join(ctx.user_items, on=["user_id", *GROUP])
    return finalize(c.select("request_id", "item_id", pl.col("last_ts").cast(pl.Float64).alias("score")), ctx)


def _covis_base(ctx: Context) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Отсортированные последовательности событий (без ботов) за covis_days и число пользователей на объявление."""
    cfg, t = ctx.cfg, ctx.t
    t0 = t - cfg.covis_days * DAY
    win = ctx.before.filter(pl.col("ts") >= t0)
    seq = _collect(
        win.join(_heavy_users(win, cfg), on="user_id", how="anti")
        .select(
            "user_id", "item_id", "ts", "microcat_id", "region_id",
            # вес в целых «тысячных»: суммы целых не зависят от порядка сложения (воспроизводимость)
            (pl.col("event").cast(pl.Utf8).replace_strict(EVENT_WEIGHT, return_dtype=pl.Float64)
             * (1 + 3 * (pl.col("ts") - t0) / (t - t0)) * 1000).round().cast(pl.Int64).alias("ew"),
        )
        .sort("user_id", "ts", "item_id")
    )
    item_users = _collect(win.group_by("item_id").agg(pl.col("user_id").n_unique().alias("n")))
    return seq, item_users


def build_covis(ctx: Context, query_items: pl.Series) -> dict[str, pl.DataFrame]:
    """Co-visitation внутри группы за один проход по последовательностям пользователей.

    Возвращает две таблицы (считаем только для src из query_items; в проде — для всего каталога офлайн):
    - covis: пары событий одного пользователя на расстоянии ≤ covis_max_lag шагов и ≤ covis_max_dt
      (обе стороны). n_users — число пользователей, cos — нормировка на популярность,
      w — сумма весов «тип события × свежесть» (сообщение 6, избранное 3, просмотр 1;
      свежие пары до 4 раз весомее — схема из решений Kaggle OTTO);
    - next: направленный «следующий шаг» src → dst за ≤ next_max_lag шагов и ≤ next_max_dt
      (медианный интервал между событиями ~1 мин), вес 1/шаг.
    """
    cfg = ctx.cfg
    if "covis_seq" not in ctx.shared:  # не зависит от запросов — считаем один раз на срез
        ctx.shared["covis_seq"], ctx.shared["item_users"] = _covis_base(ctx)
    seq, item_users = ctx.shared["covis_seq"], ctx.shared["item_users"]
    q = pl.Series(query_items.unique(), dtype=pl.Int32)
    cols = ["user_id", "item_id", "ts", "microcat_id", "region_id", "ew"]
    cov_parts, next_parts = [], []
    for lag in range(1, cfg.covis_max_lag + 1):
        s = (
            seq.lazy()
            .with_columns([pl.col(c).shift(-lag).alias(f"{c}_n") for c in cols])
            .filter(
                (pl.col("user_id") == pl.col("user_id_n"))
                & (pl.col("microcat_id") == pl.col("microcat_id_n"))
                & (pl.col("region_id") == pl.col("region_id_n"))
                & (pl.col("ts_n") - pl.col("ts") <= cfg.covis_max_dt)
                & (pl.col("item_id") != pl.col("item_id_n"))
            )
        )
        # обе стороны пары: src должен быть из query_items; вес пары — вес события на стороне dst
        both = pl.concat([
            s.filter(pl.col("item_id").is_in(q)).select("user_id", src="item_id", dst="item_id_n", w="ew_n"),
            s.filter(pl.col("item_id_n").is_in(q)).select("user_id", src="item_id_n", dst="item_id", w="ew"),
        ])
        cov_parts.append(_collect(both.group_by("user_id", "src", "dst").agg(pl.col("w").max())))
        if lag <= cfg.next_max_lag:
            nxt = s.filter(pl.col("item_id").is_in(q) & (pl.col("ts_n") - pl.col("ts") <= cfg.next_max_dt)).select(
                "user_id", src="item_id", dst="item_id_n", w=pl.lit(6000 // lag, dtype=pl.Int64))  # ~1/шаг
            next_parts.append(_collect(nxt.unique()))

    def finish(parts: list[pl.DataFrame], prefix: str) -> pl.DataFrame:
        pairs = (pl.concat(parts).group_by("user_id", "src", "dst").agg(pl.col("w").max())
                 .group_by("src", "dst").agg(pl.len().alias("n_users"), (pl.col("w").sum() / 1000).alias("w")))
        pairs = (
            pairs.join(item_users.rename({"item_id": "src", "n": "n_src"}), on="src")
            .join(item_users.rename({"item_id": "dst", "n": "n_dst"}), on="dst")
            .with_columns((pl.col("n_users") / (pl.col("n_src") * pl.col("n_dst")).sqrt()).alias("cos"))
            .sort(["src", "w", "dst"], descending=[False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1).over("src").alias("r"))
            .filter(pl.col("r") <= cfg.covis_top_k * 3)
            .drop("r", "n_src", "n_dst")
        )
        return pairs

    return {"covis": finish(cov_parts, "co"), "next": finish(next_parts, "na")}


def build_c2c(ctx: Context, query_items: pl.Series) -> pl.DataFrame:
    """«Написал → написал»: объявления, по которым один пользователь написал в пределах 24ч (та же группа).

    Avito обучала item2vec для блока похожих именно на последовательных контактах — это самый
    «покупательский» сигнал схожести. Таблица разреженная, поэтому окно — v2m_days.
    """
    cfg, t = ctx.cfg, ctx.t
    win = ctx.before.filter(pl.col("ts") >= t - cfg.v2m_days * DAY)
    win = win.join(_heavy_users(win, cfg), on="user_id", how="anti")
    msgs = win.filter(pl.col("event") == "first_text_message").select("user_id", "item_id", "ts", *GROUP)
    q = pl.DataFrame({"item_id": query_items.unique().cast(pl.Int32)}).lazy()
    a = msgs.join(q, on="item_id", how="semi").rename({"item_id": "src", "ts": "ts_a"})
    pairs = _collect(
        a.join(msgs.rename({"item_id": "dst"}), on=["user_id", *GROUP])
        .filter(((pl.col("ts") - pl.col("ts_a")).abs() <= cfg.c2c_max_dt) & (pl.col("src") != pl.col("dst")))
        .select("user_id", "src", "dst").unique()
        .group_by("src", "dst").agg(pl.len().alias("n_users"))
        .sort(["src", "n_users", "dst"], descending=[False, True, False])
    )
    return pairs


def _heavy_users(win: pl.LazyFrame, cfg: Config) -> pl.LazyFrame:
    """Аномально активные пользователи (боты, перекупщики) — исключаем из i2i-статистик."""
    return win.group_by("user_id").len().filter(pl.col("len") > cfg.covis_max_user_events).select("user_id")


def build_v2m(ctx: Context, query_items: pl.Series) -> pl.DataFrame:
    """Направленные переходы: пользователь посмотрел src, а в течение 24ч написал по dst (та же группа).

    Это сигнал, ближе всего совпадающий с таргетом. n_users — число различных пользователей,
    rate — доля просмотревших src, которые затем написали по dst.
    """
    cfg, t = ctx.cfg, ctx.t
    win = ctx.before.filter(pl.col("ts") >= t - cfg.v2m_days * DAY)
    win = win.join(_heavy_users(win, cfg), on="user_id", how="anti")
    q = pl.DataFrame({"item_id": query_items.unique().cast(pl.Int32)}).lazy()
    views = win.filter(pl.col("event") == "view").join(q, on="item_id", how="semi").select(
        "user_id", pl.col("item_id").alias("src"), "ts", *GROUP)
    msgs = win.filter(pl.col("event") == "first_text_message").select(
        "user_id", pl.col("item_id").alias("dst"), pl.col("ts").alias("ts_m"), *GROUP)
    pairs = _collect(
        views.join(msgs, on=["user_id", *GROUP])
        .filter((pl.col("ts_m") > pl.col("ts")) & (pl.col("ts_m") - pl.col("ts") <= cfg.v2m_max_dt)
                & (pl.col("src") != pl.col("dst")))
        .select("user_id", "src", "dst").unique()
        .group_by("src", "dst").agg(pl.len().alias("n_users"))
    )
    viewers = _collect(views.group_by("src").agg(pl.col("user_id").n_unique().alias("n_src")))
    return (
        pairs.join(viewers, on="src")
        .with_columns((pl.col("n_users") / (pl.col("n_src") + 5)).alias("rate"))  # сглаженная конверсия
        .sort(["src", "n_users", "dst"], descending=[False, True, False])
    )


def _user_seeds(ctx: Context) -> pl.DataFrame:
    """Недавние объявления пользователя в группе запроса с весом по давности (для персонализированного i2i)."""
    cfg, t = ctx.cfg, ctx.t
    return (
        ctx.requests.select("request_id", "user_id", *GROUP)
        .join(ctx.user_items, on=["user_id", *GROUP])
        .filter(pl.col("last_ts") >= t - cfg.pi2i_days * DAY)
        .select("request_id", pl.col("item_id").alias("src"), "last_ts", "is_fav", "has_msg", "n_views",
                ((pl.col("last_ts") - t).cast(pl.Float64) / cfg.pi2i_tau).exp().alias("w"))
    )


def covis_query_items(ctx: Context) -> pl.Series:
    """src-объявления: все anchor + недавние объявления пользователей в группе запроса."""
    recent = ctx.requests.select("user_id", *GROUP).join(ctx.user_items, on=["user_id", *GROUP]).filter(
        pl.col("last_ts") >= ctx.t - ctx.cfg.pi2i_days * DAY
    )
    return pl.concat([ctx.requests["anchor_item_id"], recent["item_id"]]).unique()


def source_covis_anchor(ctx: Context, covis: pl.DataFrame) -> pl.DataFrame:
    c = ctx.requests.select("request_id", pl.col("anchor_item_id").alias("src")).join(covis, on="src")
    return finalize(c.select("request_id", pl.col("dst").alias("item_id"), pl.col("w").cast(pl.Float64).alias("score")),
                    ctx, ctx.cfg.source_top_k)


def source_next_anchor(ctx: Context, nxt: pl.DataFrame) -> pl.DataFrame:
    """Что смотрят сразу после anchor (≤3 шага, ≤5 мин)."""
    c = ctx.requests.select("request_id", pl.col("anchor_item_id").alias("src")).join(nxt, on="src")
    return finalize(c.select("request_id", pl.col("dst").alias("item_id"), pl.col("w").cast(pl.Float64).alias("score")),
                    ctx, ctx.cfg.source_top_k)


def _seed_sum(ctx: Context, table: pl.DataFrame, col: str) -> pl.DataFrame:
    """Сумма связей кандидата с недавними объявлениями пользователя, взвешенная по давности."""
    c = _user_seeds(ctx).join(table, on="src").group_by("request_id", pl.col("dst").alias("item_id")).agg(
        isum(pl.col("w") * pl.col(col)).alias("score"))
    return finalize(c, ctx, ctx.cfg.source_top_k)


def source_next_user(ctx: Context, nxt: pl.DataFrame) -> pl.DataFrame:
    return _seed_sum(ctx, nxt, "w_tab")


def source_c2c_user(ctx: Context, c2c: pl.DataFrame) -> pl.DataFrame:
    return _seed_sum(ctx, c2c, "n_users")


def source_v2m_anchor(ctx: Context, v2m: pl.DataFrame) -> pl.DataFrame:
    """Что писали пользователи, смотревшие anchor."""
    c = ctx.requests.select("request_id", pl.col("anchor_item_id").alias("src")).join(v2m, on="src")
    return finalize(c.select("request_id", pl.col("dst").alias("item_id"), pl.col("n_users").cast(pl.Float64).alias("score")),
                    ctx, ctx.cfg.source_top_k)


def source_v2m_user(ctx: Context, v2m: pl.DataFrame) -> pl.DataFrame:
    """Что писали пользователи, смотревшие недавние объявления пользователя (взвешенная сумма конверсий)."""
    c = _user_seeds(ctx).join(v2m, on="src").group_by("request_id", pl.col("dst").alias("item_id")).agg(
        isum(pl.col("w") * pl.col("rate")).alias("score"))
    return finalize(c, ctx, ctx.cfg.source_top_k)


def source_pi2i(ctx: Context, covis: pl.DataFrame) -> pl.DataFrame:
    """Персонализированный i2i: сумма соседей недавних объявлений пользователя с весом по давности."""
    c = _user_seeds(ctx).join(covis, on="src").group_by("request_id", pl.col("dst").alias("item_id")).agg(
        isum(pl.col("w") * pl.col("cos")).alias("score"))
    return finalize(c, ctx, ctx.cfg.source_top_k)


def _item_activity(ctx: Context, days: int) -> pl.LazyFrame:
    """Счётчики объявления за последние days дней + мета каталога. Сообщения важнее избранного, избранное — просмотров."""
    t = ctx.t
    return (
        ctx.before.filter(pl.col("ts") >= t - days * DAY)
        .group_by("item_id")
        .agg(
            (pl.col("event") == "first_text_message").sum().alias("msgs"),
            (pl.col("event") == "favorite").sum().alias("favs"),
            (pl.col("event") == "view").sum().alias("views"),
        )
        .join(ctx.catalog.lazy().select("item_id", *GROUP, "location_id"), on="item_id")
        .with_columns((pl.col("msgs") * 100 + pl.col("favs") * 10 + pl.col("views")).cast(pl.Float64).alias("score"))
    )


def _top_by(lf: pl.LazyFrame, keys: list[str], k: int) -> pl.DataFrame:
    return _collect(
        lf.sort([*keys, "score", "item_id"], descending=[False] * len(keys) + [True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over(keys).alias("r"))
        .filter(pl.col("r") <= k)
        .drop("r")
    )


def source_popular(ctx: Context, level: str, days: int | None = None) -> pl.DataFrame:
    """Популярное в микрокатегории × (локация anchor | регион) за последние days дней."""
    cfg = ctx.cfg
    act = _item_activity(ctx, days or cfg.pop_days)
    if level == "location":
        top = _top_by(act, ["microcat_id", "location_id"], cfg.pop_top_k)
        c = ctx.requests.select("request_id", "microcat_id", pl.col("anchor_location_id").alias("location_id")).join(
            top.select("microcat_id", "location_id", "item_id", "score"), on=["microcat_id", "location_id"])
    else:
        top = _top_by(act, GROUP, cfg.pop_top_k)
        c = ctx.requests.select("request_id", *GROUP).join(top.select(*GROUP, "item_id", "score"), on=GROUP)
    return finalize(c.select("request_id", "item_id", "score"), ctx, cfg.pop_top_k)


def source_fresh(ctx: Context) -> pl.DataFrame:
    """Новые объявления (первое событие за последние сутки) в локации anchor — холодный старт."""
    cfg, t = ctx.cfg, ctx.t
    fresh = ctx.first_seen.filter(pl.col("first_ts") >= t - cfg.fresh_days * DAY).select("item_id")
    act = _item_activity(ctx, cfg.fresh_days).join(fresh.lazy(), on="item_id", how="semi")
    top = _top_by(act, ["microcat_id", "location_id"], cfg.fresh_top_k)
    c = ctx.requests.select("request_id", "microcat_id", pl.col("anchor_location_id").alias("location_id")).join(
        top.select("microcat_id", "location_id", "item_id", "score"), on=["microcat_id", "location_id"])
    return finalize(c.select("request_id", "item_id", "score"), ctx, cfg.fresh_top_k)


def generate_all(ctx: Context, verbose: bool = True) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
    """Все источники + i2i-таблицы (covis, next, v2m, c2c), которые нужны и для признаков."""
    import time

    out: dict[str, pl.DataFrame] = {}
    tables: dict[str, pl.DataFrame] = {}

    def run(store, name, fn, *a):
        t0 = time.time()
        store[name] = fn(*a)
        if verbose and isinstance(store[name], pl.DataFrame):
            print(f"  {name:<14} rows={store[name].height:>10,}  {time.time() - t0:6.1f}s", flush=True)

    run(out, "history", source_history, ctx)
    q = covis_query_items(ctx)
    t0 = time.time()
    tables.update(build_covis(ctx, q))
    if verbose:
        print(f"  covis+next     rows={tables['covis'].height:>10,} / {tables['next'].height:,}  {time.time() - t0:6.1f}s")
    run(tables, "v2m", build_v2m, ctx, q)
    run(tables, "c2c", build_c2c, ctx, q)
    nxt = tables["next"].rename({"w": "w_tab"})
    run(out, "covis_anchor", source_covis_anchor, ctx, tables["covis"])
    run(out, "pi2i", source_pi2i, ctx, tables["covis"])
    run(out, "next_anchor", source_next_anchor, ctx, tables["next"])
    run(out, "next_user", source_next_user, ctx, nxt)
    run(out, "v2m_anchor", source_v2m_anchor, ctx, tables["v2m"])
    run(out, "v2m_user", source_v2m_user, ctx, tables["v2m"])
    run(out, "c2c_user", source_c2c_user, ctx, tables["c2c"])
    run(out, "pop_location", source_popular, ctx, "location")
    run(out, "trend_location", source_popular, ctx, "location", ctx.cfg.trend_days)
    run(out, "pop_group", source_popular, ctx, "group")
    run(out, "fresh_location", source_fresh, ctx)
    return out, tables


# веса источников в RRF-бейзлайне (подобраны вручную на валидации)
RRF_WEIGHTS = {"history": 2.0, "covis_anchor": 1.0, "pi2i": 1.0, "v2m_anchor": 1.0, "v2m_user": 1.0,
               "next_anchor": 1.0, "next_user": 1.0, "c2c_user": 0.5,
               "pop_location": 0.7, "trend_location": 0.7, "pop_group": 0.3, "fresh_location": 0.5}


def rrf_merge(sources: dict[str, pl.DataFrame], weights: dict[str, float], k: int) -> pl.DataFrame:
    """Reciprocal Rank Fusion: score = Σ w_s / (k + rank_s). Простое слияние без обучения (бейзлайн)."""
    parts = [
        df.select("request_id", "item_id", (weights.get(name, 1.0) / (k + pl.col("rank"))).alias("s"))
        for name, df in sources.items()
    ]
    merged = pl.concat(parts).group_by("request_id", "item_id").agg(isum(pl.col("s"), 1e9).alias("score"))
    return merged.sort(["request_id", "score", "item_id"], descending=[False, True, False]).with_columns(
        pl.int_range(1, pl.len() + 1).over("request_id").alias("rank"))
