"""Пул кандидатов и признаки для ранкера.

Все признаки считаются по событиям строго до момента отсечения t (point-in-time),
поэтому одинаково строятся для обучающих срезов и для теста - без утечек из будущего.
"""

from __future__ import annotations

import polars as pl

from .candidates import Context, _user_seeds, isum
from .config import DAY, GROUP, HOUR
from .data import _collect

CAT_FEATURES = ["cat_microcat"]
SOURCES = ["history", "covis_anchor", "pi2i", "next_anchor", "next_user", "v2m_anchor", "v2m_user", "c2c_user",
           "pop_location", "trend_location", "pop_group", "fresh_location"]

# ключевые скоры, для которых добавляем ранг внутри запроса (абсолютные значения сильно
# различаются между группами, а ранкеру важен порядок кандидатов внутри выдачи)
IN_REQUEST_RANK = ["score_pi2i", "pi2i_max_cos", "pi2i_sum_w", "next_sum_w", "score_history", "ui_views",
                   "it_views_1d", "it_users_1d", "it_views_6h", "it_msg_rate", "co_anchor_w"]


def build_pool(sources: dict[str, pl.DataFrame], caps: dict) -> pl.DataFrame:
    """Пул = объединение top-cap каждого источника. Ранги и скоры источников — признаки,
    причём берутся из полного списка источника (а не только из попавшей в пул части)."""
    members = pl.concat([
        (df if caps.get(name) is None else df.filter(pl.col("rank") <= caps[name])).select("request_id", "item_id")
        for name, df in sources.items() if name in SOURCES
    ]).unique()
    pool = members
    for name in SOURCES:
        df = sources[name].select("request_id", "item_id",
                                  pl.col("rank").cast(pl.Int32).alias(f"rank_{name}"),
                                  pl.col("score").cast(pl.Float32).alias(f"score_{name}"))
        pool = pool.join(df, on=["request_id", "item_id"], how="left")
    return pool.with_columns(
        pl.sum_horizontal([pl.col(f"rank_{n}").is_not_null() for n in SOURCES]).cast(pl.Int8).alias("n_sources")
    ).sort("request_id", "item_id")


def item_stats(ctx: Context, items: pl.Series) -> pl.DataFrame:
    """Активность объявления в окнах 1д / 7д / вся история, возраст и давность последнего события."""
    t = ctx.t
    ev = ctx.before.join(pl.DataFrame({"item_id": items.unique()}).lazy(), on="item_id", how="semi")
    is_v, is_f, is_m = (pl.col("event") == e for e in ("view", "favorite", "first_text_message"))
    d1, d7 = pl.col("ts") >= t - DAY, pl.col("ts") >= t - 7 * DAY
    h1, h6 = pl.col("ts") >= t - HOUR, pl.col("ts") >= t - 6 * HOUR
    st = _collect(ev.group_by("item_id").agg(
        (is_v & h1).sum().alias("it_views_1h"), (is_v & h6).sum().alias("it_views_6h"),
        (is_m & h6).sum().alias("it_msgs_6h"), pl.col("user_id").filter(d1).n_unique().alias("it_users_1d"),
        (is_v & d1).sum().alias("it_views_1d"), (is_f & d1).sum().alias("it_favs_1d"), (is_m & d1).sum().alias("it_msgs_1d"),
        (is_v & d7).sum().alias("it_views_7d"), (is_f & d7).sum().alias("it_favs_7d"), (is_m & d7).sum().alias("it_msgs_7d"),
        is_v.sum().alias("it_views_all"), is_m.sum().alias("it_msgs_all"),
        pl.col("user_id").filter(d7).n_unique().alias("it_users_7d"),
        ((t - pl.col("ts").min()) / HOUR).alias("it_age_h"),
        ((t - pl.col("ts").max()) / HOUR).alias("it_since_last_h"),
    ))
    return st.with_columns(
        # сглаженная конверсия просмотра в сообщение
        ((pl.col("it_msgs_all") + 0.05) / (pl.col("it_views_all") + 10)).alias("it_msg_rate"),
        ((pl.col("it_msgs_7d") + 0.05) / (pl.col("it_views_7d") + 10)).alias("it_msg_rate_7d"),
        (pl.col("it_views_1d") / (pl.col("it_views_7d") + 1)).alias("it_trend_1d_7d"),
    )


def request_context(ctx: Context) -> pl.DataFrame:
    """Признаки запроса: активность пользователя, размер группы, свежесть anchor."""
    t, req = ctx.t, ctx.requests
    users = req.select("user_id").unique().lazy()
    u = _collect(ctx.before.join(users, on="user_id", how="semi").group_by("user_id").agg(
        pl.len().alias("u_events"),
        (pl.col("event") == "first_text_message").sum().alias("u_msgs"),
        (pl.col("ts") >= t - DAY).sum().alias("u_events_1d"),
        pl.col("item_id").n_unique().alias("u_items"),
    ))
    ug = ctx.user_items.group_by("user_id", *GROUP).agg(
        pl.len().alias("ug_items"), pl.col("n_views").sum().alias("ug_views"),
        pl.col("has_msg").sum().alias("ug_msgs"),
        (pl.col("last_ts") >= t - DAY).sum().alias("ug_items_1d"),
    )
    gsize = ctx.catalog.group_by(GROUP).agg(pl.len().alias("g_size"))
    lsize = ctx.catalog.group_by("microcat_id", pl.col("location_id").alias("anchor_location_id")).agg(
        pl.len().alias("loc_size"))
    return (
        req.join(u, on="user_id", how="left")
        .join(ug, on=["user_id", *GROUP], how="left")
        .join(gsize, on=GROUP, how="left")
        .join(lsize, on=["microcat_id", "anchor_location_id"], how="left")
        .with_columns(((t - pl.col("anchor_ts")) / HOUR).alias("anchor_age_h"))
        .with_columns((pl.col("u_msgs") / pl.col("u_events")).alias("u_msg_rate"))
    )


def user_location_share(ctx: Context) -> pl.DataFrame:
    """Доля взаимодействий пользователя в группе, приходящаяся на каждую локацию."""
    ui = ctx.user_items.join(ctx.catalog.select("item_id", "location_id"), on="item_id")
    return ui.group_by("user_id", *GROUP, "location_id").agg(pl.len().alias("n")).with_columns(
        (pl.col("n") / pl.col("n").sum().over("user_id", *GROUP)).alias("u_loc_share")).drop("n")


def build_features(ctx: Context, pool: pl.DataFrame, tables: dict[str, pl.DataFrame],
                   req_ctx: pl.DataFrame, it_stats: pl.DataFrame, u_loc: pl.DataFrame) -> pl.DataFrame:
    """Склеивает все признаки для пар (request, item) из пула."""
    t = ctx.t
    covis, v2m = tables["covis"], tables["v2m"]
    v2 = v2m.select(pl.col("src").alias("anchor_item_id"), pl.col("dst").alias("item_id"),
                    pl.col("n_users").alias("v2m_anchor_users"), pl.col("rate").alias("v2m_anchor_rate"))
    anchor_stats = it_stats.select(pl.col("item_id").alias("anchor_item_id"),
                                   pl.col("it_views_7d").alias("anchor_views_7d"),
                                   pl.col("it_msg_rate").alias("anchor_msg_rate"))
    co = covis.select(pl.col("src").alias("anchor_item_id"), pl.col("dst").alias("item_id"),
                      pl.col("n_users").alias("co_anchor_users"), pl.col("cos").alias("co_anchor_cos"),
                      pl.col("w").alias("co_anchor_w"))
    na = tables["next"].select(pl.col("src").alias("anchor_item_id"), pl.col("dst").alias("item_id"),
                               pl.col("w").alias("next_anchor_w"), pl.col("n_users").alias("next_anchor_users"))
    cc = tables["c2c"].select(pl.col("src").alias("anchor_item_id"), pl.col("dst").alias("item_id"),
                              pl.col("n_users").alias("c2c_anchor_users"))
    ui = ctx.user_items.select("user_id", "item_id", "n_views", "n_views_1d", "is_fav", "last_ts", "first_ts")
    df = (
        pool.lazy()
        .join(req_ctx.lazy(), on="request_id", how="left")
        .join(ctx.catalog.lazy().select("item_id", "location_id"), on="item_id", how="left")
        .join(ui.lazy(), on=["user_id", "item_id"], how="left")
        .join(it_stats.lazy(), on="item_id", how="left")
        .join(anchor_stats.lazy(), on="anchor_item_id", how="left")
        .join(co.lazy(), on=["anchor_item_id", "item_id"], how="left")
        .join(v2.lazy(), on=["anchor_item_id", "item_id"], how="left")
        .join(na.lazy(), on=["anchor_item_id", "item_id"], how="left")
        .join(cc.lazy(), on=["anchor_item_id", "item_id"], how="left")
        .join(u_loc.lazy(), on=["user_id", *GROUP, "location_id"], how="left")
        .with_columns(
            (pl.col("location_id") == pl.col("anchor_location_id")).cast(pl.Int8).alias("same_location"),
            pl.col("n_views").fill_null(0).alias("ui_views"),
            pl.col("is_fav").fill_null(False).cast(pl.Int8).alias("ui_fav"),
            ((t - pl.col("last_ts")) / HOUR).alias("ui_since_last_h"),
            ((t - pl.col("first_ts")) / HOUR).alias("ui_since_first_h"),
            (pl.col("last_ts") >= pl.col("anchor_ts")).cast(pl.Int8).alias("ui_after_anchor"),
            pl.col("u_loc_share").fill_null(0.0),
            pl.col("co_anchor_users").fill_null(0),
            pl.col("co_anchor_cos").fill_null(0.0),
            pl.col("co_anchor_w").fill_null(0.0),
            pl.col("next_anchor_w").fill_null(0.0),
            pl.col("next_anchor_users").fill_null(0),
            pl.col("c2c_anchor_users").fill_null(0),
            pl.col("v2m_anchor_users").fill_null(0),
            pl.col("v2m_anchor_rate").fill_null(0.0),
            pl.col("n_views_1d").fill_null(0).alias("ui_views_1d"),
            # порядок объявления среди просмотренных пользователем в этой выдаче (1 — самое свежее)
            pl.col("last_ts").rank("min", descending=True).over("request_id").alias("ui_recency_rank"),
            # свежесть объявления относительно anchor: просмотрено ли «вокруг» anchor
            ((pl.col("last_ts") - pl.col("anchor_ts")).abs() / HOUR).alias("ui_dt_anchor_h"),
        )
        # микрокатегория — категориальный признак (27 значений), регион и локации — только через сравнения
        .with_columns(pl.col("microcat_id").cast(pl.Utf8).alias("cat_microcat"))
        .drop("n_views", "n_views_1d", "is_fav", "last_ts", "first_ts", "anchor_ts", "location_id", "anchor_location_id",
              *GROUP, "anchor_item_id")
    )
    out = _collect(df).join(seed_aggregates(ctx, pool, tables), on=["request_id", "item_id"], how="left")
    out = out.with_columns([
        (pl.col(c).rank("average", descending=True).over("request_id") / pl.len().over("request_id")).alias(f"rq_{c}")
        for c in IN_REQUEST_RANK if c in out.columns
    ])
    # числа во float32 — вдвое меньше памяти; id оставляем как есть
    keep = {"request_id", "item_id", "user_id", *CAT_FEATURES}
    return out.with_columns([pl.col(c).cast(pl.Float32) for c in out.columns if c not in keep])


def seed_aggregates(ctx: Context, pool: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Агрегаты связи кандидата с недавней историей пользователя в группе по каждой i2i-таблице.

    Как в топ-решениях Kaggle OTTO: для каждой матрицы — max, сумма с весом по давности
    (τ=48ч и τ=1ч), число «затравок», вклад последних 6 часов и отдельно через избранное /
    сообщения / повторные просмотры.
    """
    t = ctx.t
    seeds = _user_seeds(ctx).with_columns(
        ((t - pl.col("last_ts")) <= 6 * HOUR).alias("recent"),
        ((pl.col("last_ts") - t).cast(pl.Float64) / HOUR).exp().alias("w1h"),
    ).lazy()
    keys = pool.select("request_id", "item_id").lazy()

    def agg(table: pl.DataFrame, cols: list[str], exprs) -> pl.LazyFrame:
        return (seeds.join(table.lazy().select("src", pl.col("dst").alias("item_id"), *cols), on="src")
                .join(keys, on=["request_id", "item_id"], how="semi")
                .group_by("request_id", "item_id").agg(exprs))

    cov = agg(tables["covis"].rename({"w": "cw"}), ["n_users", "cos", "cw"], [
        pl.col("cos").max().alias("pi2i_max_cos"),
        pl.len().alias("pi2i_n_seeds"),
        isum(pl.col("w") * pl.col("n_users")).alias("pi2i_sum_users"),
        isum(pl.col("w") * pl.col("cw")).alias("pi2i_sum_w"),
        isum(pl.col("w1h") * pl.col("cw")).alias("pi2i_sum_w_1h"),
        pl.col("cw").max().alias("pi2i_max_w"),
        isum(pl.col("cos") * pl.col("recent")).alias("pi2i_recent_cos"),
        # связь через объявления, к которым интерес был сильнее просмотра
        isum(pl.col("cos") * pl.col("is_fav")).alias("pi2i_fav_cos"),
        isum(pl.col("cos") * pl.col("has_msg")).alias("pi2i_msg_cos"),
        isum(pl.col("cos") * (pl.col("n_views") >= 2)).alias("pi2i_reviewed_cos"),
    ])
    nxt = agg(tables["next"].rename({"w": "nw"}), ["nw"], [
        pl.col("nw").max().alias("next_max_w"),
        isum(pl.col("w") * pl.col("nw")).alias("next_sum_w"),
        isum(pl.col("w1h") * pl.col("nw")).alias("next_sum_w_1h"),
        pl.len().alias("next_n_seeds"),
    ])
    v2m = agg(tables["v2m"], ["n_users", "rate"], [
        pl.col("rate").max().alias("v2m_max_rate"),
        pl.len().alias("v2m_n_seeds"),
        pl.col("n_users").sum().alias("v2m_sum_users"),
        isum(pl.col("rate") * pl.col("recent")).alias("v2m_recent_rate"),
    ])
    c2c = agg(tables["c2c"], ["n_users"], [
        isum(pl.col("w") * pl.col("n_users")).alias("c2c_sum"),
        pl.len().alias("c2c_n_seeds"),
    ])
    out = keys
    for part in (cov, nxt, v2m, c2c):
        out = out.join(part, on=["request_id", "item_id"], how="left")
    return _collect(out).fill_null(0)


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in {"request_id", "item_id", "user_id", "label", "label_view"}]
