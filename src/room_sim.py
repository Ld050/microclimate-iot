"""Физическая модель учебного помещения и модель датчиков узла ESP32.

Модель нужна в трёх местах:
  * генерация набора данных за 8 недель (generate_dataset.py);
  * виртуальные узлы, которые публикуют показания в MQTT в реальном времени (node_sim.py);
  * симуляция управления HVAC (этап 5), где эта же модель играет роль "реального" помещения.

Температура: двухузловая RC-модель (воздух + стены).
CO2 и абсолютная влажность: уравнения баланса массы.
Все параметры подобраны под аудиторию 12 x 8 x 3.5 м на 40 мест.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

RHO_CP = 1.2 * 1005.0  # Дж/(м3*К), теплоёмкость единицы объёма воздуха


# ----------------------------------------------------------------------------- параметры
@dataclass
class RoomParams:
    name: str = "A101"
    volume: float = 336.0         # м3
    capacity: int = 40
    C_air: float = 2.0e6          # Дж/К  воздух + мебель
    C_mass: float = 2.5e7         # Дж/К  стены, перекрытия
    H_am: float = 800.0           # Вт/К  воздух <-> стены
    H_win: float = 60.0           # Вт/К  воздух <-> улица (окна)
    H_wall: float = 45.0          # Вт/К  стены <-> улица
    q_inf: float = 0.019          # м3/с  инфильтрация (~0.2 обмена/ч)
    q_vent_max: float = 0.32      # м3/с  приточно-вытяжная установка на 100 %
    q_window: float = 0.15        # м3/с  открытое окно
    hr_eff: float = 0.5           # КПД рекуператора
    P_heat_max: float = 10000.0   # Вт    отопление
    fan_kw_max: float = 0.5       # кВт   вентиляторы на 100 %
    co2_gen: float = 5.2e-6       # м3/с CO2 на человека (сидячая работа)
    heat_person: float = 75.0     # Вт    явная теплота на человека
    moist_person: float = 50.0 / 3600.0  # г/с влаги на человека
    moist_buffer: float = 3.0     # влагоёмкость мебели/отделки, множитель к объёму
    co2_out: float = 420.0        # ppm   наружный воздух
    solar_peak: float = 1500.0    # Вт    максимум солнечных притоков


ROOMS = {
    "A101": RoomParams(),
    "B204": RoomParams(name="B204", volume=126.0, capacity=16, C_air=0.9e6, C_mass=1.1e7,
                       H_am=380.0, H_win=30.0, H_wall=22.0, q_inf=0.007, q_vent_max=0.13,
                       q_window=0.10, P_heat_max=4500.0, fan_kw_max=0.25, solar_peak=500.0),
}


@dataclass
class RoomState:
    Ta: float = 20.0     # °C воздух
    Tm: float = 19.5     # °C стены
    C: float = 450.0     # ppm CO2
    w: float = 5.0       # г/м3 абсолютная влажность


# ----------------------------------------------------------------------------- психрометрия
def sat_abs_humidity(T: float) -> float:
    """Абсолютная влажность насыщения, г/м3 (формула Магнуса)."""
    e_s = 6.112 * math.exp(17.62 * T / (243.12 + T))  # гПа
    return 216.7 * e_s / (T + 273.15)


def rh_from_w(w: float, T: float) -> float:
    return float(np.clip(100.0 * w / sat_abs_humidity(T), 0.0, 100.0))


# ----------------------------------------------------------------------------- один шаг модели
def step(p: RoomParams, s: RoomState, dt: float, *, T_out: float, w_out: float, n_people: float,
         u_vent: float, u_heat: float, window: bool, solar: float) -> RoomState:
    """Явный шаг Эйлера. dt в секундах (60 с достаточно: постоянные времени > 10 мин)."""
    q_vent = p.q_vent_max * u_vent
    q_win = p.q_window if window else 0.0
    q_nat = p.q_inf + q_win                     # без рекуперации
    P_heat = p.P_heat_max * u_heat

    Q_air = (p.H_am * (s.Tm - s.Ta) + p.H_win * (T_out - s.Ta)
             + RHO_CP * q_nat * (T_out - s.Ta)
             + RHO_CP * q_vent * (1 - p.hr_eff) * (T_out - s.Ta)
             + P_heat + p.heat_person * n_people + 0.6 * solar)
    Q_mass = p.H_am * (s.Ta - s.Tm) + p.H_wall * (T_out - s.Tm) + 0.4 * solar

    q_tot = q_vent + q_nat
    dC = (n_people * p.co2_gen * 1e6 + q_tot * (p.co2_out - s.C)) / p.volume
    dw = (n_people * p.moist_person + q_tot * (w_out - s.w)) / (p.volume * p.moist_buffer)

    return RoomState(Ta=s.Ta + dt * Q_air / p.C_air,
                     Tm=s.Tm + dt * Q_mass / p.C_mass,
                     C=s.C + dt * dC,
                     w=max(0.5, s.w + dt * dw))


def energy_kwh(p: RoomParams, u_heat: float, u_vent: float, dt: float) -> tuple[float, float]:
    """Энергия за шаг: отопление и вентиляторы (закон вентилятора ~ u^3)."""
    e_heat = p.P_heat_max * u_heat * dt / 3.6e6
    e_fan = p.fan_kw_max * (u_vent ** 3) * dt / 3600.0
    return e_heat, e_fan


# ----------------------------------------------------------------------------- погода
def make_weather(index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Зимняя погода для резко-континентального климата (январь-март).

    Сезонный тренд, суточный ход, синоптические колебания AR(1) с памятью ~3 суток,
    облачность по дням (влияет на солнечные притоки)."""
    n = len(index)
    t_days = (index - index[0]).total_seconds().values / 86400.0
    seasonal = -14.0 + 8.0 * t_days / max(t_days[-1], 1.0)          # -14 -> -6 °C
    hour = index.hour.values + index.minute.values / 60.0
    diurnal = 4.0 * np.cos(2 * np.pi * (hour - 15.0) / 24.0)          # максимум в 15:00

    # синоптика: AR(1) по часам, потом интерполяция на минуты
    n_h = int(np.ceil(n / 60)) + 2
    phi = math.exp(-1.0 / 72.0)
    syn_h = np.zeros(n_h)
    for i in range(1, n_h):
        syn_h[i] = phi * syn_h[i - 1] + rng.normal(0, 4.5 * math.sqrt(1 - phi ** 2))
    syn = np.interp(np.arange(n) / 60.0, np.arange(n_h), syn_h)

    T_out = seasonal + diurnal + syn + rng.normal(0, 0.15, n)
    rh_out = np.clip(82 - 8 * np.cos(2 * np.pi * (hour - 15.0) / 24.0) + 0.5 * syn
                     + rng.normal(0, 1.0, n), 45, 98)
    w_out = np.array([rh / 100 * sat_abs_humidity(t) for rh, t in zip(rh_out, T_out)])

    day = (t_days // 1).astype(int)
    cloud_day = rng.uniform(0.15, 1.0, day.max() + 1)                 # 1 = ясно
    sun = np.clip(np.sin(np.pi * (hour - 8.6) / (17.4 - 8.6)), 0, None)
    sun[(hour < 8.6) | (hour > 17.4)] = 0.0
    solar_frac = sun * cloud_day[day]
    return pd.DataFrame({"T_out": T_out, "RH_out": rh_out, "w_out": w_out,
                         "solar_frac": solar_frac}, index=index)


# ----------------------------------------------------------------------------- присутствие людей
SLOTS = [(8, 30, 9, 50), (10, 0, 11, 20), (11, 30, 12, 50),
         (13, 40, 15, 0), (15, 10, 16, 30), (16, 40, 18, 0)]


def make_timetable(p: RoomParams, rng: np.random.Generator) -> dict:
    """Недельное расписание: (день недели, номер пары) -> размер группы."""
    tt = {}
    for dow in range(6):
        for k in range(len(SLOTS)):
            prob = 0.72 if dow < 5 else (0.35 if k < 3 else 0.0)
            if dow < 5 and k == 5:
                prob = 0.4
            if rng.random() < prob:
                tt[(dow, k)] = int(rng.integers(int(0.3 * p.capacity), int(0.95 * p.capacity) + 1))
    return tt


def make_occupancy(index: pd.DatetimeIndex, p: RoomParams, rng: np.random.Generator,
                   timetable: dict | None = None) -> np.ndarray:
    """Число людей в каждую минуту. Люди приходят и уходят по отдельности."""
    if timetable is None:
        timetable = make_timetable(p, rng)
    t0 = index[0]
    minutes = int((index[-1] - t0).total_seconds() // 60) + 1
    occ = np.zeros(minutes, dtype=float)
    days = pd.date_range(t0.normalize(), index[-1].normalize(), freq="D")

    def add(start_min, end_min, n, spread_in=(-10, 5), spread_out=(-3, 3)):
        for _ in range(n):
            a = int(start_min + rng.integers(spread_in[0], spread_in[1] + 1))
            b = int(end_min + rng.integers(spread_out[0], spread_out[1] + 1))
            # часть студентов выходит на перерыв посреди пары не бывает, но кто-то уходит раньше
            if rng.random() < 0.05:
                b = int(start_min + rng.integers(20, max(21, end_min - start_min)))
            a, b = max(a, 0), min(b, minutes)
            if b > a:
                occ[a:b] += 1

    for d in days:
        base = int((d - t0).total_seconds() // 60)
        dow = d.dayofweek
        for k, (h1, m1, h2, m2) in enumerate(SLOTS):
            size = timetable.get((dow, k))
            if size is None or rng.random() < 0.07:          # отмена пары
                continue
            n = int(rng.binomial(size, 0.85))
            add(base + h1 * 60 + m1, base + h2 * 60 + m2, n)
        if dow < 5 and rng.random() < 0.3:                  # вечернее мероприятие
            add(base + 18 * 60 + 30, base + 20 * 60 + 30,
                int(rng.integers(int(0.4 * p.capacity), p.capacity + 1)))
        if dow < 6:                                           # уборка
            add(base + 19 * 60 + 45, base + 20 * 60 + 20, 1, (0, 5), (0, 5))
    return occ[: len(index)]


# ----------------------------------------------------------------------------- базовая автоматика здания
class LegacyBMS:
    """Как управляется помещение во время сбора данных (существующая автоматика).

    Отопление: радиаторы с термостатическим клапаном (П-регулятор с зоной 2 К),
    уставка 21 °C по будням 06:30-18:30 и в субботу 07:30-14:00, иначе 17 °C.
    Вентиляция: по расписанию 50 % в будни 08:00-18:00, иногда не включается.
    Окна: студенты открывают на перемене, когда душно."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.window_left = 0
        self.ahu_off_days: set = set()

    def plan_days(self, index: pd.DatetimeIndex):
        for d in pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D"):
            if self.rng.random() < 0.1:
                self.ahu_off_days.add(d.date())

    def __call__(self, ts: pd.Timestamp, s: RoomState, n_people: float) -> tuple[float, float, bool]:
        h = ts.hour + ts.minute / 60.0
        dow = ts.dayofweek
        occupied_sched = (dow < 5 and 6.5 <= h < 18.5) or (dow == 5 and 7.5 <= h < 14.0)
        sp = 21.0 if occupied_sched else 17.0
        u_heat = float(np.clip((sp + 1.0 - s.Ta) / 2.0, 0.0, 1.0))
        u_vent = 0.5 if (dow < 5 and 8.0 <= h < 18.0 and ts.date() not in self.ahu_off_days) else 0.0

        if self.window_left > 0:
            self.window_left -= 1
        else:
            m = ts.hour * 60 + ts.minute
            in_break = any(0 <= m - (h2 * 60 + m2) < 10 for (_, _, h2, m2) in SLOTS)
            if n_people > 0 and in_break and s.C > 1200 and self.rng.random() < 0.08:
                self.window_left = int(self.rng.integers(5, 16))
            elif n_people > 0 and s.C > 1800 and self.rng.random() < 0.01:
                self.window_left = int(self.rng.integers(3, 10))
        return u_heat, u_vent, self.window_left > 0


# ----------------------------------------------------------------------------- датчики узла
@dataclass
class SensorNode:
    """Узел ESP32: SHT31 (T, RH), SCD30 (CO2 + свои T/RH), PIR-датчик движения.

    Погрешности взяты из даташитов: SHT31 ±0.2 °C / ±2 %RH, SCD30 ±(30 ppm + 3 %).
    После калибровки (см. отчёт) остаются шум и небольшой остаточный сдвиг."""
    node_id: str
    rng: np.random.Generator
    co2_drift_per_day: float = 0.0      # ppm/сутки, старение NDIR-сенсора
    t_offset: float = 0.05               # остаточный сдвиг SHT31 после калибровки
    rh_offset: float = 0.8
    scd30_self_heat: float = 0.9         # SCD30 греет сам себя, его T завышена
    co2_tau_s: float = 90.0              # инерция NDIR-сенсора
    _co2_lag: float | None = field(default=None, repr=False)
    seq: int = 0

    def measure(self, ts: pd.Timestamp, s: RoomState, n_people: float, days_from_start: float,
                dt: float = 60.0) -> dict:
        r = self.rng
        if self._co2_lag is None:
            self._co2_lag = s.C
        a = 1 - math.exp(-dt / self.co2_tau_s)
        self._co2_lag += a * (s.C - self._co2_lag)
        true_c = self._co2_lag + self.co2_drift_per_day * days_from_start
        # на узле CO2 читается 3 раза за минуту, отправляется медиана (edge-фильтр)
        reads = true_c + r.normal(0, 8 + 0.01 * true_c, 3)
        co2 = float(np.median(reads))
        rh_true = rh_from_w(s.w, s.Ta)
        pir = 1 if (n_people > 0 and r.random() < 1 - math.exp(-0.9 * n_people)) or r.random() < 0.003 else 0
        self.seq += 1
        return {
            "ts": ts, "node": self.node_id, "seq": self.seq,
            "temp_c": round(s.Ta + self.t_offset + r.normal(0, 0.05), 2),
            "temp2_c": round(s.Ta + self.scd30_self_heat + r.normal(0, 0.15), 2),
            "rh_pct": round(float(np.clip(rh_true + self.rh_offset + r.normal(0, 0.5), 0, 100)), 1),
            "co2_ppm": int(round(max(co2, 0))),
            "pir": pir,
            "rssi_dbm": int(np.clip(r.normal(-61, 4), -95, -35)),
        }


# ----------------------------------------------------------------------------- полный прогон
def simulate(room: str, start: str, days: int, seed: int, controller=None,
             occupancy: np.ndarray | None = None, weather: pd.DataFrame | None = None,
             init: RoomState | None = None) -> pd.DataFrame:
    """Прогон помещения с шагом 1 мин. Возвращает истинное состояние и управление."""
    p = ROOMS[room]
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 1440, freq="min")
    if weather is None:
        weather = make_weather(index, rng)
    if occupancy is None:
        occupancy = make_occupancy(index, p, rng)
    if controller is None:
        controller = LegacyBMS(rng)
        controller.plan_days(index)

    s = init or RoomState(Ta=19.0, Tm=18.5, C=p.co2_out + 20, w=weather["w_out"].iloc[0] + 1.0)
    T_out = weather["T_out"].values
    w_out = weather["w_out"].values
    solar = weather["solar_frac"].values * p.solar_peak
    out = np.zeros((len(index), 9))
    for i, ts in enumerate(index):
        u_heat, u_vent, window = controller(ts, s, occupancy[i])
        e_h, e_f = energy_kwh(p, u_heat, u_vent, 60.0)
        out[i] = (s.Ta, rh_from_w(s.w, s.Ta), s.C, occupancy[i], u_heat, u_vent, float(window), e_h, e_f)
        s = step(p, s, 60.0, T_out=T_out[i], w_out=w_out[i], n_people=occupancy[i],
                 u_vent=u_vent, u_heat=u_heat, window=window, solar=solar[i])
    df = pd.DataFrame(out, index=index, columns=["T_true", "RH_true", "CO2_true", "occupancy", "u_heat",
                                                 "u_vent", "window", "e_heat_kwh", "e_fan_kwh"])
    df = df.join(weather[["T_out", "RH_out", "w_out", "solar_frac"]])
    df.index.name = "ts"
    return df
