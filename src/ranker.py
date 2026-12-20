"""Модели ранжирования: CatBoostRanker (YetiRank) и LightGBM (LambdaRank) + смешивание по рангам."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from .config import Config
from .features import CAT_FEATURES


def _sorted(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("request_id", "item_id")  # строки одного запроса должны идти подряд


class CBModel:
    name = "catboost"

    def __init__(self, cfg: Config, train_dir: Path):
        self.cfg, self.train_dir, self.model, self.best_iter = cfg, train_dir, None, None

    def _pool(self, df: pl.DataFrame, feats: list[str], label: bool) -> Pool:
        df = _sorted(df)
        return Pool(data=df.select(feats).to_pandas(), label=df["label"].to_numpy() if label else None,
                    group_id=df["request_id"].to_numpy(), cat_features=[c for c in feats if c in CAT_FEATURES])

    def fit(self, train: pl.DataFrame, feats: list[str], val: pl.DataFrame | None = None, iterations: int | None = None):
        cfg = self.cfg
        self.model = CatBoostRanker(
            loss_function=cfg.cb_loss, eval_metric="NDCG:top=10", iterations=iterations or cfg.cb_iterations,
            learning_rate=cfg.cb_learning_rate, depth=cfg.cb_depth, l2_leaf_reg=cfg.cb_l2,
            random_seed=cfg.seed, thread_count=cfg.thread_count, verbose=100, train_dir=str(self.train_dir),
            early_stopping_rounds=cfg.cb_early_stopping if val is not None else None, use_best_model=val is not None,
        )
        self.model.fit(self._pool(train, feats, True), eval_set=self._pool(val, feats, True) if val is not None else None)
        self.best_iter = self.model.get_best_iteration() + 1 if val is not None else iterations
        return self

    def predict(self, df: pl.DataFrame, feats: list[str]) -> np.ndarray:
        return self.model.predict(self._pool(df, feats, False))

    def importance(self, feats: list[str]) -> np.ndarray:
        return self.model.get_feature_importance(type="PredictionValuesChange")

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    @classmethod
    def load(cls, cfg: Config, path: Path) -> "CBModel":
        m = cls(cfg, Path("."))
        m.model = CatBoostRanker()
        m.model.load_model(str(path))
        return m


class LGBModel:
    name = "lightgbm"

    def __init__(self, cfg: Config):
        self.cfg, self.model, self.best_iter = cfg, None, None

    @staticmethod
    def _frame(df: pl.DataFrame, feats: list[str]):
        x = df.select(feats).to_pandas()
        for c in feats:
            if c in CAT_FEATURES:
                x[c] = x[c].astype("category")
        return x

    def _params(self) -> dict:
        cfg = self.cfg
        return dict(
            objective="lambdarank", metric="ndcg", eval_at=[10], lambdarank_truncation_level=20,
            learning_rate=cfg.lgb_learning_rate, num_leaves=cfg.lgb_num_leaves, min_data_in_leaf=cfg.lgb_min_data_in_leaf,
            # сильная регуляризация: без неё LambdaRank переобучается за ~50 итераций
            feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, min_gain_to_split=0.01,
            seed=cfg.seed, deterministic=True, force_row_wise=True, num_threads=cfg.thread_count, verbose=-1,
        )

    def _dataset(self, df: pl.DataFrame, feats: list[str], ref=None) -> lgb.Dataset:
        df = _sorted(df)
        groups = df.group_by("request_id", maintain_order=True).len()["len"].to_numpy()
        return lgb.Dataset(self._frame(df, feats), label=df["label"].to_numpy(), group=groups, reference=ref,
                           categorical_feature=[c for c in feats if c in CAT_FEATURES], free_raw_data=True)

    def fit(self, train: pl.DataFrame, feats: list[str], val: pl.DataFrame | None = None, iterations: int | None = None):
        dtrain = self._dataset(train, feats)
        callbacks = [lgb.log_evaluation(100)]
        valid_sets = []
        if val is not None:
            valid_sets = [self._dataset(val, feats, ref=dtrain)]
            callbacks.append(lgb.early_stopping(self.cfg.lgb_early_stopping, verbose=True))
        self.model = lgb.train(self._params(), dtrain, num_boost_round=iterations or self.cfg.lgb_iterations,
                               valid_sets=valid_sets, callbacks=callbacks)
        self.best_iter = self.model.best_iteration if val is not None else None  # None — все деревья
        return self

    def predict(self, df: pl.DataFrame, feats: list[str]) -> np.ndarray:
        return self.model.predict(self._frame(_sorted(df), feats), num_iteration=self.best_iter)

    def importance(self, feats: list[str]) -> np.ndarray:
        imp = self.model.feature_importance(importance_type="gain")
        return 100 * imp / max(imp.sum(), 1e-9)

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    @classmethod
    def load(cls, cfg: Config, path: Path) -> "LGBModel":
        m = cls(cfg)
        m.model = lgb.Booster(model_file=str(path))
        return m


def rank_by_score(df: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    """df должен быть отсортирован по (request_id, item_id) — в том же порядке, что и scores."""
    return (_sorted(df).select("request_id", "item_id").with_columns(pl.Series("score", scores))
            .sort(["request_id", "score", "item_id"], descending=[False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1).over("request_id").alias("rank")))


def blend(df: pl.DataFrame, scores: dict[str, np.ndarray], weights: dict[str, float]) -> pl.DataFrame:
    """Смешивание по нормированным рангам внутри запроса (шкалы скоров у моделей разные)."""
    base = _sorted(df).select("request_id", "item_id")
    parts = []
    for name, s in scores.items():
        r = base.with_columns(pl.Series("s", s)).with_columns(
            (pl.col("s").rank("average").over("request_id") / pl.len().over("request_id")).alias(name))
        parts.append(r[name])
    total = sum(weights[n] * p for n, p in zip(scores.keys(), parts))
    return rank_by_score(df, total.to_numpy())


class AuxViewModel:
    """Вспомогательная модель: «пользователь посмотрит/добавит в избранное кандидата в ближайшие 24ч».

    Сообщения редки, а ~85% объявлений, по которым пишут, пользователь сначала смотрит в тот же
    день. Плотная метка «будет просмотрено» даёт на порядок больше позитивов; предсказание этой
    модели подаётся основному ранкеру как признак (стекинг). Модель для среза t обучается на
    срезе t-24ч — так нет утечки, и это повторяет прод: модель «вчерашнего» дня скорит сегодня.
    """

    def __init__(self, cfg: Config):
        self.cfg, self.model = cfg, None

    def fit(self, df: pl.DataFrame, feats: list[str]):
        x = LGBModel._frame(df, feats)
        params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                      seed=self.cfg.seed, deterministic=True, force_row_wise=True,
                      num_threads=self.cfg.thread_count, verbose=-1)
        ds = lgb.Dataset(x, label=df["label_view"].to_numpy(),
                         categorical_feature=[c for c in feats if c in CAT_FEATURES])
        self.model = lgb.train(params, ds, num_boost_round=self.cfg.aux_rounds)
        return self

    def predict(self, df: pl.DataFrame, feats: list[str]) -> np.ndarray:
        return self.model.predict(LGBModel._frame(df, feats))

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    @classmethod
    def load(cls, cfg: Config, path: Path) -> "AuxViewModel":
        m = cls(cfg)
        m.model = lgb.Booster(model_file=str(path))
        return m
