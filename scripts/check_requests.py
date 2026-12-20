"""Проверка гипотезы о том, как построены тестовые запросы.

Гипотеза: запрос = (пользователь, группа microcat×region), anchor - последний просмотр
активного объявления группы в окне [T-6ч, T); в тест попали пары с непустым таргетом.
Скрипт сравнивает эмуляцию с реальными requests и распределения на прошлом отсечении.

    python -m scripts.check_requests --data-dir data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.config import DAY, GROUP, HOUR, T_CUTOFF, Config
from src.data import _collect, load_catalog, load_events, load_test_requests, prepare_cache
from src.split import build_requests, build_targets, select_requests

pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
pl.Config.set_float_precision(4)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(200)


def describe(name: str, req: pl.DataFrame, events: pl.LazyFrame, t: int) -> dict:
    """Сводка, по которой сравниваем эмуляцию с тестом."""
    users = req.select("user_id").unique()
    msg_users = _collect(
        events.filter((pl.col("event") == "first_text_message") & (pl.col("ts") < t))
        .select("user_id").unique().join(users.lazy(), on="user_id", how="semi")
    )
    per_user = req.group_by("user_id").len()["len"]
    d = {
        "set": name,
        "requests": req.height,
        "users": users.height,
        "req_per_user_mean": per_user.mean(),
        "req_per_user_p50": per_user.quantile(0.5),
        "req_per_user_p90": per_user.quantile(0.9),
        "req_per_user_max": per_user.max(),
        "user_ever_msg": msg_users.height / max(users.height, 1),
        "h_to_t_p25": ((t - req["anchor_ts"]) / HOUR).quantile(0.25),
        "h_to_t_p50": ((t - req["anchor_ts"]) / HOUR).quantile(0.5),
        "h_to_t_p75": ((t - req["anchor_ts"]) / HOUR).quantile(0.75),
    }
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    args = ap.parse_args()
    cfg = Config()

    prepare_cache(args.data_dir, args.cache_dir)
    events, catalog = load_events(args.cache_dir), load_catalog(args.cache_dir)
    test = load_test_requests(args.data_dir, catalog)

    print("## 1. Совпадение эмуляции с тестом на T")
    print("anchor с null region в каталоге:", test.filter(pl.col("region_id") == -(2**31)).height)
    emu = build_requests(events, catalog, T_CUTOFF, cfg)
    j = test.join(emu.select("user_id", *GROUP, pl.col("anchor_item_id").alias("emu_anchor"),
                             pl.col("anchor_ts").alias("emu_ts")), on=["user_id", *GROUP], how="left")
    print(j.select(
        pl.col("emu_anchor").is_not_null().mean().alias("test_pair_in_emulation"),
        (pl.col("emu_anchor") == pl.col("anchor_item_id")).mean().alias("same_anchor"),
        (pl.col("emu_ts") == pl.col("anchor_ts")).mean().alias("same_anchor_ts"),
    ))
    mism = j.filter(pl.col("emu_anchor").is_not_null() & (pl.col("emu_ts") != pl.col("anchor_ts")))
    if mism.height:
        print("если anchor не совпал: часов между тестовым и эмулированным anchor:")
        print(((mism["emu_ts"] - mism["anchor_ts"]) / HOUR).describe())
    emu_test_users = emu.join(test.select("user_id").unique(), on="user_id", how="semi")
    cover = emu_test_users.join(test.select("user_id", *GROUP), on=["user_id", *GROUP], how="semi").height
    print(f"пар (user, группа) у тестовых пользователей в эмуляции: {emu_test_users.height}, из них в тесте: "
          f"{cover} ({cover / max(emu_test_users.height, 1):.3f})")
    print(f"всего в эмуляции на T: пар {emu.height}, пользователей {emu['user_id'].n_unique()}")

    print("\n## 2. Сравнение распределений: тест vs эмуляция на t = T - 24ч при разных правилах отбора")
    t = T_CUTOFF - DAY
    req_all = build_requests(events, catalog, t, cfg)
    tg = build_targets(events, catalog, req_all, t, cfg)
    rows = [describe("TEST (T)", test, events, T_CUTOFF)]
    for mode in ("all", "user_with_target", "with_target"):
        rows.append(describe(f"emu:{mode}", select_requests(req_all, tg, mode), events, t))
    print(pl.DataFrame(rows))
    n_rel = tg.group_by("request_id").len()["len"]
    print(f"|R_q| у запросов с таргетом: mean={n_rel.mean():.3f} p50={n_rel.quantile(0.5)} p90={n_rel.quantile(0.9)}")


if __name__ == "__main__":
    main()
