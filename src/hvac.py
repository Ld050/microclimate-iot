"""Этап 5: управление отоплением и вентиляцией на модели помещения.

"Реальное" помещение - та же физическая модель (room_sim), те же люди и погода, что в тестовые
2 недели набора данных (23.02-08.03). Меняется только управление. Регулятор видит не правду,
а показания датчиков (шум, инерция CO2).

Стратегии:
  * legacy    - как было в здании (термостаты + вентиляция по расписанию 50 %), точка отсчёта;
  * threshold - пороговое правило: отопление вкл/выкл с гистерезисом, вентиляция 100 % при CO2 > порога;
  * pid       - ПИД-регуляторы: температура -> отопление, CO2 -> вентиляция (td = 0 даёт ПИ);
  * mpc       - упрощённый MPC: каждые 5 минут берём прогноз XGBoost (этап 3) и перебираем режимы
                отопления и вентиляции на 30 минут вперёд, выбирая минимум "энергия + штраф за дискомфорт".
"""
from __future__ import annotations

import math
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd

from prep import RAW, make_features, ROOT
from room_sim import ROOMS, RoomState, SensorNode, energy_kwh, sat_abs_humidity, simulate, step

P = ROOMS["A101"]
START, END = "2026-02-23", "2026-03-08 23:59"
T_LO, T_HI = 20.0, 24.0          # допустимая температура при людях
CO2_LIMIT = 1000.0               # допустимый CO2 при людях


def schedule_occupied(ts: pd.Timestamp) -> bool:
    """Расписание здания: когда держим дневную уставку (как в LegacyBMS)."""
    h = ts.hour + ts.minute / 60
    return (ts.dayofweek < 5 and 6.5 <= h < 18.5) or (ts.dayofweek == 5 and 7.5 <= h < 14.0)


def comfort_mode(ts: pd.Timestamp, ctx: dict) -> bool:
    """Новые стратегии держат дневную уставку по расписанию ИЛИ когда датчик движения видел людей
    в последние 15 минут (вечерние мероприятия вне расписания)."""
    return schedule_occupied(ts) or ctx.get("presence", False)


def baseline_vent(ts: pd.Timestamp) -> float:
    """Как вентиляция работала в обучающих данных (её "помнит" модель прогноза)."""
    h = ts.hour + ts.minute / 60
    return 0.5 if (ts.dayofweek < 5 and 8.0 <= h < 18.0) else 0.0


# ----------------------------------------------------------------------------- стратегии
class Legacy:
    name = "legacy"

    def __call__(self, ts, m, ctx):
        sp = 21.0 if schedule_occupied(ts) else 17.0
        return float(np.clip((sp + 1.0 - m["temp_c"]) / 2.0, 0, 1)), baseline_vent(ts)


class Threshold:
    name = "threshold"

    def __init__(self, co2_on: float = 1000.0, sp: float = 21.0, band: float = 0.5, co2_hyst: float = 200.0):
        self.co2_on, self.sp, self.band, self.hyst = co2_on, sp, band, co2_hyst
        self.heat, self.vent = 0.0, 0.0

    def __call__(self, ts, m, ctx):
        sp = self.sp if comfort_mode(ts, ctx) else 17.0
        if m["temp_c"] < sp - self.band:
            self.heat = 1.0
        elif m["temp_c"] > sp + self.band:
            self.heat = 0.0
        if m["co2_ppm"] > self.co2_on:
            self.vent = 1.0
        elif m["co2_ppm"] < self.co2_on - self.hyst:
            self.vent = 0.0
        return self.heat, self.vent


class PID:
    """ПИД-регулятор. D считается по измерению (чтобы смена уставки не давала скачок) и сглаживается
    фильтром первого порядка с постоянной tf_min: шум датчика иначе дёргает выход. td_min=0 - это ПИ."""

    def __init__(self, kp, ti_min, td_min=0.0, tf_min=5.0, lo=0.0, hi=1.0, sign=1.0):
        self.kp, self.ti, self.lo, self.hi, self.sign = kp, ti_min * 60.0, lo, hi, sign
        self.td, self.tf = td_min * 60.0, tf_min * 60.0
        self.i, self.d, self.y_prev = 0.0, 0.0, None

    def __call__(self, sp, y, dt=60.0):
        e = self.sign * (sp - y)
        if self.td > 0:
            dy = 0.0 if self.y_prev is None else (y - self.y_prev) / dt
            self.y_prev = y
            self.d += dt / (self.tf + dt) * (-self.sign * self.kp * self.td * dy - self.d)
        u = self.kp * e + self.i + self.d
        if self.lo < u < self.hi or (u <= self.lo and e > 0) or (u >= self.hi and e < 0):   # anti-windup
            self.i += self.kp * e * dt / self.ti
        return float(np.clip(self.kp * e + self.i + self.d, self.lo, self.hi))


class PIDStrategy:
    name = "pid"

    def __init__(self, co2_sp: float = 800.0, sp: float = 21.0, td_t: float = 0.0, td_c: float = 0.0):
        self.co2_sp, self.sp = co2_sp, sp
        self.t_pi = PID(kp=0.6, ti_min=40, td_min=td_t)
        self.c_pi = PID(kp=1 / 300, ti_min=20, td_min=td_c, sign=-1.0)

    def __call__(self, ts, m, ctx):
        sp = self.sp if comfort_mode(ts, ctx) else 17.0
        return self.t_pi(sp, m["temp_c"]), self.c_pi(self.co2_sp, m["co2_ppm"])


class MPC:
    """Прогноз ML + простая физика для перебора режимов.

    1) XGBoost даёт CO2 и T через 30 минут "как обычно", то есть при той вентиляции и отоплении,
       что были в обучающих данных (вентиляция по расписанию, термостат).
    2) Из прогноза CO2 выводим, сколько CO2 будут выделять люди (G): решаем уравнение баланса массы
       при обычном расходе воздуха. То же для тепла: сколько "лишнего" тепла даст комната.
    3) Для каждого режима (отопление 0..1, вентиляция 0..1 с шагом 0.25) пересчитываем CO2 и T через 30 мин
       с найденными G и теплом, считаем стоимость и берём минимум. Режим держим 5 минут.
    """
    name = "mpc"
    H = 1800.0
    C_EFF = 3.0e6        # эффективная теплоёмкость на 30 мин (воздух + быстрая часть стен), оценка

    def __init__(self, w_comfort: float = 1.0, sp: float = 21.0, co2_target: float = 900.0, observer: bool = True,
                 model_error: float = 0.0):
        self.w, self.sp, self.co2_target, self.observer = w_comfort, sp, co2_target, observer
        # что регулятор "думает" о комнате; model_error=0.2 - объём, расход и мощность отопления завышены на 20 %
        k = 1.0 + model_error
        self.room = replace(P, volume=P.volume * k, q_vent_max=P.q_vent_max * k, P_heat_max=P.P_heat_max * k)
        self.models = {v: pickle.load(open(ROOT / "models" / f"xgb_{v}.pkl", "rb")) for v in ["T", "CO2"]}
        self.features = self.models["T"]["features"]
        self.u = (0.5, 0.0)
        self.levels = [0.0, 0.25, 0.5, 0.75, 1.0]

    def _forecast(self, hist5: pd.DataFrame, t_out5: pd.Series):
        f = make_features(hist5, t_out5).iloc[[-1]][self.features]
        if f.isna().any(axis=None):
            return None
        out = {}
        for v, col in [("T", "temp_c"), ("CO2", "co2_ppm")]:
            pr = self.models[v]["model"].predict(f.to_numpy())[0]
            out[v] = hist5[col].iloc[-1] + pr[1]          # +30 мин
        return out

    def __call__(self, ts, m, ctx):
        if ts.minute % 5 != 0 or ctx["hist5"] is None:
            return self.u
        fc = self._forecast(ctx["hist5"], ctx["t_out5"])
        occ_sched = comfort_mode(ts, ctx)
        sp = self.sp if occ_sched else 17.0
        c0, t0 = ctx["hist5"]["co2_ppm"].iloc[-1], ctx["hist5"]["temp_c"].iloc[-1]
        if fc is None:                                     # нет истории - безопасный режим
            self.u = Legacy()(ts, m, ctx)
            return self.u
        M = self.room
        V, co, H = M.volume, M.co2_out, self.H
        # 1) CO2 от людей из прогноза при "обычной" вентиляции
        q_b = M.q_inf + M.q_vent_max * baseline_vent(ts)
        e_b = math.exp(-q_b / V * H)
        c_eq = (fc["CO2"] - c0 * e_b) / (1 - e_b)
        G_ml = max(0.0, q_b * (c_eq - co))                 # м3/с * ppm
        # оценка "по факту": сколько CO2 выделяется сейчас, из роста за последние 5 мин при нашем текущем расходе
        # (наблюдатель возмущения; закрывает систематическую ошибку прогноза при полной аудитории)
        c_prev = ctx["hist5"]["co2_ppm"].iloc[-2]
        q_now = M.q_inf + M.q_vent_max * self.u[1]
        G_obs = max(0.0, V * (c0 - c_prev) / 300.0 + q_now * (c0 - co))
        G = max(G_ml, G_obs) if self.observer else G_ml
        people_expected = G > 0.5 * M.co2_gen * 1e6 or m["pir"] > 0      # хотя бы полчеловека
        # 2) тепло: прогноз T при обычном термостате -> поправка на наш выбор
        u_h_b = float(np.clip((sp + 1.0 - t0) / 2.0, 0, 1))
        best, best_u = np.inf, self.u
        T_out = ctx["T_out"]
        for uv in self.levels:
            q = M.q_inf + M.q_vent_max * uv
            e = math.exp(-q / V * H)
            c30 = (co + G / q) + (c0 - co - G / q) * e
            vent_loss_diff = 1206 * M.q_vent_max * (uv - baseline_vent(ts)) * (1 - M.hr_eff) * (t0 - T_out)
            for uh in self.levels:
                dP = M.P_heat_max * (uh - u_h_b) - vent_loss_diff
                t30 = fc["T"] + dP * H / self.C_EFF
                eh, ef = energy_kwh(M, uh, uv, H)
                energy = eh + ef
                lo = (sp - 0.5) if occ_sched else 16.5
                t_pen = max(0.0, lo - t30) ** 2 + max(0.0, t30 - (T_HI - 0.5)) ** 2
                c_pen = (max(0.0, c30 - self.co2_target) / 100.0) ** 2 if people_expected else 0.0
                j = energy + self.w * (4.0 * t_pen + c_pen)
                if j < best:
                    best, best_u = j, (uh, uv)
        self.u = best_u
        return self.u


# ----------------------------------------------------------------------------- прогон
def load_conditions() -> pd.DataFrame:
    tr = pd.read_csv(RAW / "truth_A101.csv", parse_dates=["ts"]).set_index("ts")
    return tr.loc[START:END]


def fresh_conditions(seed: int, start: str = "2026-03-09", days: int = 14) -> pd.DataFrame:
    """Новые две недели: другое расписание, другие люди и погода. Настройки регуляторов на них не подбирались."""
    return simulate("A101", start, days, seed)


def run(strategy, cond: pd.DataFrame | None = None, seed: int = 5) -> dict:
    cond = load_conditions() if cond is None else cond
    rng = np.random.default_rng(seed)
    node = SensorNode("sim", rng)
    first = cond.iloc[0]
    s = RoomState(Ta=first.T_true, Tm=first.T_true - 0.3, C=first.CO2_true,
                  w=first.RH_true / 100 * sat_abs_humidity(first.T_true))
    idx = cond.index
    occ, T_out, w_out = cond.occupancy.to_numpy(), cond.T_out.to_numpy(), cond.w_out.to_numpy()
    solar = cond.solar_frac.to_numpy() * P.solar_peak
    rec = np.zeros((len(idx), 6))
    buf = []                     # минутные измерения для 5-мин истории
    hist5 = None
    t_out5 = cond.T_out.resample("5min").mean()
    pir_last = []
    for i, ts in enumerate(idx):
        m = node.measure(ts, s, occ[i], 0.0)
        pir_last = (pir_last + [m["pir"]])[-15:]
        buf.append((ts, m["temp_c"], m["co2_ppm"], m["rh_pct"], m["pir"]))
        if ts.minute % 5 == 0 and len(buf) >= 5 * 26 and getattr(strategy, "name", "") == "mpc":
            b = pd.DataFrame(buf[-5 * 30:], columns=["ts", "temp_c", "co2_ppm", "rh_pct", "pir"]).set_index("ts")
            hist5 = b.resample("5min", label="left", closed="left").mean().iloc[:-1]   # только закрытые 5-минутки
        ctx = {"hist5": hist5, "t_out5": t_out5, "T_out": T_out[i], "presence": sum(pir_last) >= 2}
        u_heat, u_vent = strategy(ts, m, ctx)
        e_h, e_f = energy_kwh(P, u_heat, u_vent, 60.0)
        rec[i] = (s.Ta, s.C, u_heat, u_vent, e_h, e_f)
        s = step(P, s, 60.0, T_out=T_out[i], w_out=w_out[i], n_people=occ[i], u_vent=u_vent, u_heat=u_heat,
                 window=False, solar=solar[i])
    df = pd.DataFrame(rec, index=idx, columns=["T", "CO2", "u_heat", "u_vent", "e_heat", "e_fan"])
    df["occupancy"] = occ
    return df


def score(df: pd.DataFrame, co2_limit: float = CO2_LIMIT) -> dict:
    occ = df.occupancy > 0
    t_bad = occ & ((df["T"] < T_LO) | (df["T"] > T_HI))
    c_bad = occ & (df["CO2"] > co2_limit)
    return {"energy_kwh": df.e_heat.sum() + df.e_fan.sum(), "heat_kwh": df.e_heat.sum(), "fan_kwh": df.e_fan.sum(),
            "T_viol_h": t_bad.sum() / 60, "CO2_viol_h": c_bad.sum() / 60, "discomfort_h": (t_bad | c_bad).sum() / 60,
            "vent_travel": df.u_vent.diff().abs().sum(),        # суммарный ход заслонки, полных ходов
            "occupied_h": occ.sum() / 60, "CO2_p95_occ": df.CO2[occ].quantile(0.95), "T_mean_occ": df["T"][occ].mean()}


# ----------------------------------------------------------------------------- проверка на новых неделях
FRESH = {"legacy": lambda: Legacy(), "threshold 900": lambda: Threshold(co2_on=900),
         "pid 850": lambda: PIDStrategy(co2_sp=850), "pid 850 + D": lambda: PIDStrategy(co2_sp=850, td_c=2.0),
         "pid 950": lambda: PIDStrategy(co2_sp=950),
         "mpc 1000": lambda: MPC(w_comfort=10.0, co2_target=1000, observer=True),
         "mpc 1000, модель +20 %": lambda: MPC(w_comfort=10.0, co2_target=1000, observer=True, model_error=0.2),
         "mpc 1000, модель -20 %": lambda: MPC(w_comfort=10.0, co2_target=1000, observer=True, model_error=-0.2)}


def fresh_job(job: tuple[str, int]) -> dict:
    name, seed = job
    return {"strategy": name, "seed": seed, **score(run(FRESH[name](), fresh_conditions(seed)), CO2_LIMIT)}


def run_fresh(seeds=(301, 302, 303), workers: int = 6) -> pd.DataFrame:
    """Все стратегии с уже выбранными настройками на новых парах недель. Считается параллельно."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return pd.DataFrame(ex.map(fresh_job, [(n, s) for s in seeds for n in FRESH]))
