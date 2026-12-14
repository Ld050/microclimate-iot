# %% [markdown]
# # Этап 3. Прогнозирование микроклимата
#
# **Задача.** По последнему часу данных (шаг 5 минут) предсказать температуру и CO2 в аудитории A101
# через 15, 30 и 60 минут. Это 6 целей. Признаки - из этапа 2 (лаги, разности, скользящие статистики,
# присутствие, календарь, уличная температура), все только из прошлого.
#
# Модели предсказывают изменение `y(t+h) - y(t)`, а не само значение: так деревьям не нужно учить уровень,
# и все модели сравниваются в одинаковых условиях.
#
# * базовая модель (persistence): "через h минут будет как сейчас";
# * Ridge (линейная регрессия с регуляризацией);
# * Random Forest;
# * XGBoost (отдельная модель на каждый горизонт);
# * полносвязная сеть (MLP);
# * LSTM по окну последних 12 шагов (60 минут).
#
# Гиперпараметры подбираются по валидационной неделе (сетка ниже). Потом лучшая настройка
# переобучается на train+val и один раз проверяется на тесте (2 недели). Seed = 42 везде.

# %%
import sys, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import setup, save, C, GRAY
from forecast import run_all, tcols_of, MODELS
from prep import load_truth, HORIZONS
setup()
pd.set_option("display.width", 160)

res, tuning, preds, fitted, d, fcols = run_all()
res.to_csv(ROOT / "results" / "forecast_metrics.csv", index=False)
tuning.to_csv(ROOT / "results" / "forecast_tuning.csv", index=False)

# %% [markdown]
# ## 3.1 Подбор гиперпараметров (по валидации)

# %%
tuning.assign(val_RMSE_mean=tuning.val_RMSE_mean.round(3)).pivot_table(
    index=["model", "params"], columns="target", values="val_RMSE_mean")

# %% [markdown]
# ## 3.2 Сводная таблица метрик на тесте
#
# `skill` = 1 - RMSE модели / RMSE persistence. Больше нуля - модель лучше базовой.

# %%
show = res.copy()
show["model"] = pd.Categorical(show.model, ["Persistence"] + MODELS)
tab = show.pivot_table(index=["target", "model"], columns="horizon", values=["MAE", "RMSE", "R2", "skill_vs_persistence"],
                       observed=True)
tab = tab.reindex(columns=["MAE", "RMSE", "R2", "skill_vs_persistence"], level=0)
tab.round({c: (3 if c[0] in ("R2", "skill_vs_persistence") or True else 2) for c in tab.columns}).round(3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, var, unit in zip(axs, ["T", "CO2"], ["°C", "ppm"]):
    for i, m in enumerate(["Persistence"] + MODELS):
        r = res[(res.target == var) & (res.model == m)]
        ax.plot(r.horizon, r.RMSE, marker="o", ms=5, color=GRAY if m == "Persistence" else C[i - 1],
                ls="--" if m == "Persistence" else "-", label=m)
    ax.set_xticks(list(HORIZONS)); ax.set_xlabel("горизонт, мин"); ax.set_ylabel(f"RMSE, {unit}")
    ax.set_title(f"{var}: ошибка на тесте")
axs[1].legend(fontsize=8)
save(fig, "03_rmse_by_horizon")
plt.show()

# %% [markdown]
# ## 3.3 Время, размер, пригодность для узла

# %%
ops = res[res.model != "Persistence"].groupby("model")[["fit_s", "infer_us", "size_kb"]].mean()
ops = ops.reindex(MODELS)
ops["нужно данных"] = ["мало, хватит 1-2 недель", "много, деревья не экстраполируют", "много, то же",
                        "средне, чувствительна к масштабу", "больше всех, нужны окна 60 мин"]
ops["на ESP32 (520 КБ RAM)"] = ["да: 40 коэффициентов на цель", "нет: десятки МБ", "только маленькая версия (мало деревьев)",
                               "да после сжатия до int8", "возможно (TFLite Micro), но окно и память на пределе"]
ops.rename(columns={"fit_s": "обучение, с (на цель)", "infer_us": "прогноз, мкс/строка", "size_kb": "размер, КБ"}).round(2)

# %% [markdown]
# Время обучения - на ноутбуке (CPU), на train+val, для одной цели (3 горизонта). Время прогноза -
# пакетом на тестовой выборке, в пересчёте на одну строку.
#
# ## 3.4 Факт и прогноз

# %%
truth = load_truth("A101")
best = {"T": "RandomForest", "CO2": "XGBoost"}
days = slice("2026-02-26 06:00", "2026-02-27 20:00")
fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for ax, var, unit in zip(axs, ["T", "CO2"], ["°C", "ppm"]):
    col = f"{var}_h30"
    fact = d.loc[preds[(var, best[var])].index, col]
    shift_idx = fact.index + pd.Timedelta("30min")
    ax.plot(shift_idx, fact.values, color=C[0], lw=1.5, label="факт")
    ax.plot(shift_idx, preds[(var, best[var])][col].values, color=C[1], label=f"{best[var]}, прогноз за 30 мин")
    ax.plot(shift_idx, preds[(var, "Persistence")][col].values, color=GRAY, lw=0.9, ls="--", label="persistence")
    ax.set_xlim(pd.Timestamp(days.start), pd.Timestamp(days.stop)); ax.set_ylabel(unit)
    ax.set_title(f"{var}: прогноз на +30 мин (ось - время, на которое прогноз)")
    ax.legend(fontsize=8, ncol=3)
save(fig, "03_fact_vs_forecast")
plt.show()

# %% [markdown]
# ## 3.5 Анализ ошибок: когда и почему модель ошибается
#
# Для разбора используется "правда" симулятора (сколько людей было и открывали ли окно). Модели её не видели,
# это только для объяснения ошибок.

# %%
tr5 = truth[["occupancy", "window"]].resample("5min").max()
var, col = "CO2", "CO2_h30"
idx = preds[(var, "XGBoost")].index
fut_occ = tr5.occupancy.shift(-6).reindex(idx)
now_occ = tr5.occupancy.reindex(idx)
win_next = tr5.window.rolling(7).max().shift(-6).reindex(idx)
situ = pd.Series("пусто, без изменений", index=idx)
situ[(now_occ > 0) & (fut_occ > 0)] = "пара идёт"
situ[(now_occ == 0) & (fut_occ > 0)] = "люди придут"
situ[(now_occ > 0) & (fut_occ == 0)] = "люди уйдут"
situ[win_next > 0] = "откроют окно"
err = pd.DataFrame({m: (preds[(var, m)][col] - d.loc[idx, col]).abs() for m in ["Persistence", "Ridge", "XGBoost", "LSTM"]})
err["ситуация"] = situ
by_situ = err.groupby("ситуация").agg(["mean"]).droplevel(1, axis=1).round(1)
by_situ.insert(0, "строк", err.groupby("ситуация").size())
by_situ.to_csv(ROOT / "results" / "forecast_error_by_situation.csv", encoding="utf-8")
by_situ

# %%
fig, ax = plt.subplots(figsize=(10, 3.2))
hr = err.groupby(err.index.hour)[["Persistence", "XGBoost"]].mean()
ax.plot(hr.index, hr.Persistence, color=GRAY, ls="--", marker="o", ms=4, label="persistence")
ax.plot(hr.index, hr.XGBoost, color=C[2], marker="o", ms=4, label="XGBoost")
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("час суток"); ax.set_ylabel("MAE, ppm")
ax.set_title("CO2 +30 мин: ошибка по часам суток (тест)"); ax.legend()
save(fig, "03_error_by_hour")
plt.show()

# %%
# самые большие промахи XGBoost по CO2 +30 мин
top = err.XGBoost.nlargest(8)
pd.DataFrame({"ошибка, ppm": top.round(0), "ситуация": situ[top.index],
              "людей сейчас": now_occ[top.index], "людей через 30 мин": fut_occ[top.index]})

# %% [markdown]
# Где ошибаются модели:
#
# * **Пустая комната** - ошибка XGBoost всего 10 ppm, тут прогнозировать нечего.
# * **Пара идёт** - XGBoost 47 ppm против 185 у persistence. Рост CO2 при известном числе людей почти линейный,
#   модель его хорошо продолжает.
# * **Люди придут / уйдут** - ошибка 56-68 ppm. Модель знает сетку звонков (`min_to_slot`), но не знает,
#   будет ли пара и сколько придёт людей. Это видно только после того, как люди вошли.
# * **Откроют окно** - самая большая ошибка, 172 ppm. Окно открывают случайно, в признаках про это ничего нет.
# * Самые большие промахи - вечером около 18:15. Это вечерние мероприятия вне расписания: в 18:15 комната
#   пустая, через 30 минут там 35-38 человек, а вентиляция по расписанию уже выключена.
#
# По часам видно то же: ошибка растёт в часы пар и вечером, ночью почти ноль.
# Ridge по температуре на MAE даже хуже persistence (0.117 против 0.103 на 15 мин), хотя по RMSE лучше:
# линейная модель плохо ловит ступеньки отопления по расписанию (06:30 и 18:30) и немного ошибается всё время.

# %%
# лучшие модели сохраняются для этапа 5 (управление) и для объяснения (расширенный трек)
(ROOT / "models").mkdir(exist_ok=True)
for var in ["T", "CO2"]:
    m, p = fitted[(var, "XGBoost")]
    with open(ROOT / "models" / f"xgb_{var}.pkl", "wb") as f:
        pickle.dump({"model": m, "params": p, "features": fcols, "target_cols": tcols_of(var)}, f)
    m, p = fitted[(var, "Ridge")]
    with open(ROOT / "models" / f"ridge_{var}.pkl", "wb") as f:
        pickle.dump({"model": m, "params": p, "features": fcols, "target_cols": tcols_of(var)}, f)
print("сохранено:", sorted(x.name for x in (ROOT / "models").glob("*.pkl")))

# %% [markdown]
# ### Вывод
#
# * Все пять моделей лучше базовой на всех горизонтах. Лучшие: для CO2 - XGBoost (RMSE 30 / 58 / 134 ppm на 15 / 30 / 60 мин,
#   persistence 84 / 158 / 281), для температуры - Random Forest (0.07 / 0.12 / 0.20 °C против 0.29 / 0.51 / 0.81).
# * Самый большой выигрыш у CO2 на 15-30 минутах (skill 0.63-0.65), на 60 минутах меньше (0.52):
#   за час в комнату успевают прийти люди, про которых модель ничего не знает.
# * R² у всех выше 0.9 даже у persistence, потому что ряды очень гладкие. Поэтому R² тут мало что говорит,
#   важнее RMSE и skill.
# * LSTM хуже деревьев: данных всего 6 недель, а признаки "по часам" деревья берут готовыми.
# * Для запуска на сервере выбран XGBoost: точность почти как у лучших, размер 6.7 МБ, прогноз за микросекунды.
#   Random Forest по температуре чуть точнее, но весит 77 МБ. На самом ESP32 из этого реально только Ridge
#   или маленькая MLP (см. таблицу); но прогноз и не нужно делать на узле, он нужен серверу для управления.
#
# Утечки из будущего нет: признаки только из прошлого, нормализация обучается внутри модели на train,
# пропуски в признаках заполнялись только вперёд (ffill), между частями выброшен час, тест открыт один раз.
#
# Ограничение: данные из симулятора, где люди ведут себя по заданным в нём правилам. На реальной аудитории ошибка
# на "люди придут" будет больше.
