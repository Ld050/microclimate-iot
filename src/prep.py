"""Предобработка временных рядов узла: загрузка, очистка, пропуски, дрейф, признаки."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# хронологическое разбиение (8 недель): 5 недель обучение, 1 валидация, 2 тест
SPLITS = {"train": ("2026-01-12", "2026-02-15 23:59"),
          "val": ("2026-02-16", "2026-02-22 23:59"),
          "test": ("2026-02-23", "2026-03-08 23:59")}

VALID_RANGE = {"temp_c": (-10, 45), "temp2_c": (-10, 50), "rh_pct": (0, 100), "co2_ppm": (350, 10000)}
CO2_OUTDOOR = 420.0


def load_raw(room: str = "A101") -> pd.DataFrame:
    """Телеметрия на равномерной минутной сетке; потерянные минуты = NaN, флаг lost."""
    tel = pd.read_csv(RAW / f"telemetry_{room}.csv", parse_dates=["ts"]).set_index("ts")
    grid = pd.date_range(SPLITS["train"][0], SPLITS["test"][1], freq="min")
    df = tel.reindex(grid)
    df.index.name = "ts"
    df["lost"] = df["seq"].isna()
    return df


def load_truth(room: str = "A101") -> pd.DataFrame:
    return pd.read_csv(RAW / f"truth_{room}.csv", parse_dates=["ts"]).set_index("ts")


# ----------------------------------------------------------------------------- очистка
def invalid_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Физически невозможные значения (ошибки CRC, нули при прогреве SCD30)."""
    m = pd.DataFrame(False, index=df.index, columns=list(VALID_RANGE))
    for c, (lo, hi) in VALID_RANGE.items():
        m[c] = (df[c] < lo) | (df[c] > hi)
    return m


def hampel(x: pd.Series, window: int = 7, k: float = 5.0, min_abs: float = 0.0, causal: bool = False) -> pd.Series:
    """Фильтр Хампеля: точка - выброс, если отличается от медианы окна больше чем на k*MAD.
    center=True смотрит на 3 минуты вперёд - годится только для офлайн-очистки истории.
    causal=True - окно только из прошлого, так можно делать в реальном времени."""
    med = x.rolling(window, center=not causal, min_periods=3).median()
    mad = (x - med).abs().rolling(window, center=not causal, min_periods=3).median()
    thr = np.maximum(k * 1.4826 * mad, min_abs)
    return (x - med).abs() > thr


def clean(df: pd.DataFrame, causal: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает очищенный ряд (выбросы -> NaN) и маски, что было удалено."""
    out = df.copy()
    inv = invalid_mask(df)
    spikes = pd.DataFrame(False, index=df.index, columns=["co2_ppm", "temp_c"])
    for c in VALID_RANGE:
        out.loc[inv[c], c] = np.nan
    spikes["co2_ppm"] = hampel(out["co2_ppm"], 7, 5.0, min_abs=150.0, causal=causal)
    spikes["temp_c"] = hampel(out["temp_c"], 7, 6.0, min_abs=0.8, causal=causal)
    for c in spikes:
        out.loc[spikes[c], c] = np.nan
    return out, pd.concat({"invalid": inv, "spike": spikes}, axis=1)


# ----------------------------------------------------------------------------- пропуски
def impute(x: pd.Series, method: str, limit: int | None = None) -> pd.Series:
    if method == "ffill":
        return x.ffill(limit=limit)
    if method == "linear":
        return x.interpolate("time", limit=limit, limit_area="inside")
    if method == "seasonal":
        # значение той же минуты недели неделю назад + поправка уровня на краях пропуска
        prev_week = x.shift(7 * 1440)
        filled = x.copy()
        na = x.isna()
        level = (x - prev_week).ffill().fillna(0.0)
        filled[na] = (prev_week + level)[na]
        return filled.interpolate("time", limit_area="inside") if filled.isna().any() else filled
    raise ValueError(method)


# ----------------------------------------------------------------------------- дрейф CO2
def nightly_baseline(co2: pd.Series, pir: pd.Series) -> pd.DataFrame:
    """Ночной фон CO2: 03:00-05:00, если в комнате 3 часа никого не было.
    Пустая комната с инфильтрацией за ночь проветривается почти до уличного уровня."""
    rows = []
    for day, g in co2.groupby(co2.index.normalize()):
        w = g.between_time("03:00", "05:00")
        p = pir.loc[day + pd.Timedelta(hours=0): day + pd.Timedelta(hours=5)]
        if len(w.dropna()) > 60 and p.fillna(0).sum() <= 2:
            rows.append({"day": day, "baseline": w.median()})
    return pd.DataFrame(rows).set_index("day")


def drift_correction(co2: pd.Series, baseline: pd.DataFrame, window_nights: int = 7) -> pd.Series:
    """Каузальная поправка (по идее ABC у SCD30): сдвиг = минимум ночного фона за прошлые
    window_nights ночей минус ожидаемый фон. Минимум, а не среднее: после вечерних
    мероприятий комната за ночь не успевает проветриться, а хотя бы одна ночь в неделю
    чистая. Используются только прошлые ночи."""
    expected = CO2_OUTDOOR + 3.0
    off = (baseline["baseline"].rolling(window_nights, min_periods=3).min() - expected).clip(lower=0)
    off.index = off.index + pd.Timedelta(hours=6)       # поправка действует с 6 утра
    off = off.reindex(co2.index, method="ffill").fillna(0.0)
    return co2 - off


# ----------------------------------------------------------------------------- признаки
def resample_5min(df: pd.DataFrame) -> pd.DataFrame:
    agg = {"temp_c": "mean", "temp2_c": "mean", "rh_pct": "mean", "co2_ppm": "mean", "pir": "mean"}
    r = df[list(agg)].resample("5min").agg(agg)
    r["n_obs"] = df["temp_c"].resample("5min").count()
    return r


LAGS = [1, 2, 3, 6, 12]       # шаги по 5 мин: 5, 10, 15, 30, 60 мин назад


def make_features(d: pd.DataFrame, t_out: pd.Series | None = None) -> pd.DataFrame:
    """Только прошлое и настоящее: лаги, разности, скользящие статистики, календарь."""
    f = pd.DataFrame(index=d.index)
    for c, short in [("temp_c", "T"), ("co2_ppm", "CO2"), ("rh_pct", "RH")]:
        f[short] = d[c]
        for L in LAGS:
            f[f"{short}_lag{L}"] = d[c].shift(L)
        f[f"{short}_d1"] = d[c] - d[c].shift(1)
        f[f"{short}_d3"] = d[c] - d[c].shift(3)
        f[f"{short}_mean12"] = d[c].rolling(12, min_periods=6).mean()
        f[f"{short}_std12"] = d[c].rolling(12, min_periods=6).std()
    f["pir"] = d["pir"]
    f["pir_mean6"] = d["pir"].rolling(6, min_periods=3).mean()
    f["pir_mean12"] = d["pir"].rolling(12, min_periods=6).mean()
    h = d.index.hour + d.index.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["dow"] = d.index.dayofweek
    f["weekend"] = (d.index.dayofweek >= 5).astype(int)
    # минут до начала ближайшей пары по сетке звонков (сетка известна заранее, это не утечка)
    starts = np.array([8 * 60 + 30, 10 * 60, 11 * 60 + 30, 13 * 60 + 40, 15 * 60 + 10, 16 * 60 + 40])
    m = (d.index.hour * 60 + d.index.minute).values
    dist = starts[None, :] - m[:, None]
    dist = np.where(dist >= 0, dist, 10_000)
    f["min_to_slot"] = np.minimum(dist.min(axis=1), 240)
    if t_out is not None:
        f["T_out"] = t_out.reindex(d.index)        # с погодного сервиса, доступна в реальном времени
    return f


HORIZONS = {15: 3, 30: 6, 60: 12}   # минуты -> шаги по 5 мин


def make_targets(d: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """Цели: значение через h минут. Если в будущем ряд был восстановлен (пропуск), цель = NaN,
    чтобы модель не училась и не проверялась на собственных заполнениях."""
    t = pd.DataFrame(index=d.index)
    for c, short in [("temp_c", "T"), ("co2_ppm", "CO2")]:
        for hmin, k in HORIZONS.items():
            fut = d[c].shift(-k)
            ok = observed.astype(bool).shift(-k, fill_value=False)
            t[f"{short}_h{hmin}"] = fut.where(ok)
    return t


def split(df: pd.DataFrame, purge_steps: int = 12) -> dict[str, pd.DataFrame]:
    """Хронологическое разбиение; последние purge_steps строк каждой части выбрасываются,
    чтобы цели (до +60 мин) не залезали в следующую часть."""
    out = {}
    for name, (a, b) in SPLITS.items():
        part = df.loc[a:b]
        out[name] = part.iloc[:-purge_steps] if name != "test" else part
    return out
