"""Константы и гиперпараметры пайплайна. Все времена в микросекундах."""

from __future__ import annotations

from dataclasses import dataclass, field

US = 1_000_000
HOUR = 3600 * US
DAY = 24 * HOUR

# Момент отсечения: время в данных отсчитывается от момента сбора датасета,
# последнее событие истории находится в -1 с, таргет — следующие 24 часа.
T_CUTOFF = 0

# region_id бывает null (~0.7% событий). Заменяем на константу, чтобы такие
# объявления образовывали свою «группу», а join по ключам работал без особых случаев.
NULL_REGION = -(2**31)

EVENT_TYPES = ["view", "favorite", "first_text_message"]
GROUP = ["microcat_id", "region_id"]

# версия кода признаков: входит в ключ кэша срезов, чтобы после изменения формул
# не подхватывались признаки, посчитанные старым кодом
FEATURES_VERSION = 5


@dataclass(frozen=True)
class Config:
    # --- построение запросов и таргета (повторяет устройство теста, см. scripts/check_requests.py)
    request_window: int = 6 * HOUR  # anchor — просмотр в последние 6 часов до отсечения
    horizon: int = DAY  # таргет — первые сообщения в течение 24 часов после отсечения
    request_selection: str = "with_target"  # with_target | user_with_target | all
    target_seen_before_t: bool = True  # на валидации: таргет-объявление существовало до t

    # --- co-visitation
    covis_days: int = 21  # фиксированное окно: одинаковая история у всех срезов до T-7д
    covis_max_lag: int = 20  # пары — события пользователя на расстоянии не больше 20 шагов
    covis_max_dt: int = 4 * HOUR  # ... и не дальше 4 часов друг от друга
    covis_max_user_events: int = 3000  # пользователи-аномалии (боты) в окне не учитываются
    covis_top_k: int = 300  # соседей на src-объявление храним до 3*covis_top_k
    source_top_k: int = 400  # длина списка i2i-источников (в пул идёт меньше, см. pool_caps)

    # --- «следующий шаг»: направленные переходы за ≤3 шага и ≤5 минут
    next_max_lag: int = 3
    next_max_dt: int = 5 * 60 * US

    # --- «написал → написал»: сообщения одного пользователя в пределах 24ч
    c2c_max_dt: int = 24 * HOUR

    # --- направленные переходы «просмотрел A → написал по B» (тот же пользователь, та же группа)
    v2m_days: int = 21
    v2m_max_dt: int = 24 * HOUR

    # --- тренды: популярность в локации за последние сутки
    trend_days: int = 1

    # --- персонализированный i2i по недавней истории пользователя в группе
    pi2i_days: int = 7
    pi2i_tau: int = 48 * HOUR

    # --- популярное и новое
    pop_days: int = 3
    pop_top_k: int = 200
    fresh_days: int = 1
    fresh_top_k: int = 100

    # --- слияние источников
    rrf_k: int = 60
    n_recs: int = 10
    seed: int = 42

    # --- пул кандидатов для ранкера: сколько брать из каждого источника (None — все)
    pool_caps: dict = field(default_factory=lambda: {
        "history": None, "covis_anchor": 200, "pi2i": 400, "v2m_anchor": 100, "v2m_user": 150,
        "next_anchor": 50, "next_user": 80, "c2c_user": 30,
        "pop_location": 200, "trend_location": 150, "pop_group": 100, "fresh_location": 50,
    })

    # --- обучение ранкера
    n_train_folds: int = 5  # обучение на t = T-2д ... T-6д, валидация на T-1д
    neg_frac: float = 0.2  # доля негативов в обучающих срезах (детерминированный сэмпл по хэшу)
    # YetiRank по умолчанию делает 10 случайных перестановок на итерацию — основная статья времени;
    # 3 перестановки дают ~ту же точность при заметно более быстром обучении
    cb_loss: str = "YetiRank:permutations=3"
    cb_iterations: int = 1500
    cb_learning_rate: float = 0.08
    cb_depth: int = 8
    cb_l2: float = 3.0
    cb_early_stopping: int = 150
    use_aux: bool = True  # стекинг: признак от модели «посмотрит в ближайшие 24ч»
    aux_rounds: int = 300
    use_lgb: bool = True  # второй ранкер LightGBM LambdaRank для ансамбля
    lgb_iterations: int = 3000
    lgb_learning_rate: float = 0.03
    lgb_num_leaves: int = 63
    lgb_min_data_in_leaf: int = 500
    lgb_early_stopping: int = 150
    thread_count: int = 8  # фиксировано ради воспроизводимости
    test_chunk_requests: int = 6000  # признаки для теста считаем порциями (память)
    infer_chunk_requests: int = 30000  # кандидаты и i2i-таблицы при инференсе — порциями (для 539 тыс. запросов)


def _parse_value(raw: str, current):
    """'2h' / '7d' — время в часах/днях; остальное приводится к типу текущего значения."""
    if isinstance(current, int) and raw[-1] in "hd" and raw[:-1].isdigit():
        return int(raw[:-1]) * (HOUR if raw[-1] == "h" else DAY)
    if raw.lower() == "none":
        return None
    return type(current)(raw) if current is not None else int(raw)


def apply_overrides(cfg: Config, items: list[str] | None) -> Config:
    """Переопределение параметров из командной строки: --set covis_days=28 --set pool_caps.pi2i=300"""
    import dataclasses

    for item in items or []:
        key, raw = item.split("=", 1)
        if "." in key:  # параметр внутри словаря, например pool_caps.pi2i
            name, sub = key.split(".", 1)
            d = dict(getattr(cfg, name))
            d[sub] = _parse_value(raw, d.get(sub, 0))
            cfg = dataclasses.replace(cfg, **{name: d})
        else:
            cfg = dataclasses.replace(cfg, **{key: _parse_value(raw, getattr(cfg, key))})
    return cfg
