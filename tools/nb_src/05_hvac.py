# %% [markdown]
# # Этап 5. Решение об управлении HVAC
#
# **Модель помещения.** Используется та же физическая модель, что генерировала данные (`src/room_sim.py`): воздух + стены,
# отопление 10 кВт, приточная установка до 0.32 м3/с с рекуператором 50 %, люди, солнце, улица.
# Люди и погода - ровно те, что были в тестовые 2 недели (23.02-08.03), меняется только управление.
# Регулятор видит показания датчиков (с шумом и инерцией CO2), а оценка идёт по правде.
# Окна в этом эксперименте не открываются, чтобы сравнение было чистым.
#
# **Стратегии.**
# * `legacy` - как сейчас в здании: термостаты на радиаторах, вентиляция 50 % по расписанию 08-18 (для сравнения);
# * `threshold` - пороговое правило: отопление вкл/выкл (уставка ±0.5 °C), вентиляция 100 % при CO2 выше порога,
#   выкл при пороге минус 200 ppm;
# * `pid` - два ПИД-регулятора: температура -> отопление, CO2 -> вентиляция (уставка CO2 меняется). В основном
#   сравнении D-составляющая выключена (Td = 0, то есть ПИ), отдельно проверяется, нужна ли она;
# * `mpc` - упрощённый MPC на прогнозе этапа 3 (см. ниже).
#
# Новые стратегии держат 21 °C не только по расписанию, но и когда датчик движения видел людей в последние 15 минут.
# Иначе вечерние мероприятия сидят при 17 °C.
#
# **Как устроен MPC.** Каждые 5 минут:
# 1. XGBoost (этап 3) прогнозирует CO2 и T через 30 минут "как обычно" - то есть при той вентиляции и отоплении,
#    что были в обучающих данных.
# 2. Из прогноза CO2 по уравнению баланса массы выводим, сколько CO2 будут выделять люди в ближайшие полчаса.
#    Из прогноза T - сколько тепла будет "сверх обычного".
# 3. Перебираются 25 режимов (отопление и вентиляция по 0, 0.25 ... 1), для каждого пересчитываются CO2 и T
#    через 30 минут, и выбирается режим с минимумом: энергия за 30 мин + штраф за T вне 20.5...23.5 и за CO2 выше цели.
#
# Первый вариант (`mpc_ml_only`) брал выделение CO2 только из прогноза. На отладке выяснилось, что при полной
# аудитории прогноз занижает рост: в одном из примеров модель "видела" около 23 человек, а было 32. MPC верил
# прогнозу и недовентилировал. Поэтому основной вариант (`mpc`) берёт большее из двух: выделение по прогнозу и
# выделение "по факту" из роста CO2 за последние 5 минут при текущем расходе воздуха (наблюдатель возмущения).
# Прогноз остаётся полезен, когда люди ещё только собираются прийти или уйти. Сравниваются оба варианта.
#
# **Метрики.** Дискомфорт - часы, когда в комнате есть люди и T вне 20...24 °C или CO2 выше 1000 ppm.
# Энергия - отопление + вентиляторы, кВт·ч за 2 недели.

# %%
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import setup, save, C, GRAY
from hvac import *
setup()
pd.set_option("display.width", 160)

cond = load_conditions()
print("часов с людьми за 2 недели:", round((cond.occupancy > 0).sum() / 60, 1))

# %%
configs = [("legacy", None, Legacy())]
configs += [("threshold", v, Threshold(co2_on=v)) for v in [700, 800, 900, 1000, 1100, 1200, 1400]]
configs += [("pid", v, PIDStrategy(co2_sp=v)) for v in [550, 650, 750, 850, 950, 1050]]
configs += [("mpc_ml_only", v, MPC(w_comfort=10.0, co2_target=v, observer=False)) for v in [600, 700, 800, 900, 1000]]
configs += [("mpc", v, MPC(w_comfort=10.0, co2_target=v, observer=True)) for v in [800, 850, 900, 950, 1000]]
rows, runs = [], {}
t_all = time.time()
for name, param, st in configs:
    df = run(st, cond)
    runs[(name, param)] = df
    for lim in [800, 1000, 1200]:
        rows.append({"strategy": name, "param": param, "co2_limit": lim, **score(df, lim)})
sweep = pd.DataFrame(rows)
sweep.to_csv(ROOT / "results" / "hvac_sweep.csv", index=False)
print(f"прогонов: {len(configs)}, время {time.time() - t_all:.0f} с")

# %% [markdown]
# `param`: для threshold - порог включения вентиляции, для pid - уставка CO2, для mpc - целевой CO2 в штрафе (ppm).
# Энергия почти вся - отопление: вентиляция выбрасывает тёплый воздух, и его надо догревать (рекуператор возвращает только половину).

# %%
main = sweep[sweep.co2_limit == 1000].drop(columns=["co2_limit", "occupied_h"])
main.round(1)

# %%
fig, ax = plt.subplots(figsize=(9, 5))
colors = {"threshold": C[0], "pid": C[1], "mpc": C[2], "mpc_ml_only": C[3]}
for name, g in main[main.strategy != "legacy"].groupby("strategy"):
    g = g.sort_values("energy_kwh")
    ax.plot(g.energy_kwh, g.discomfort_h, marker="o", ms=6, color=colors[name], label=name)
    for r in g.itertuples():
        ax.annotate(f"{int(r.param)}", (r.energy_kwh, r.discomfort_h), textcoords="offset points", xytext=(4, 4),
                    fontsize=7, color="#52514e")
lg = main[main.strategy == "legacy"].iloc[0]
ax.scatter([lg.energy_kwh], [lg.discomfort_h], marker="s", s=60, color=GRAY, label="legacy (как сейчас)", zorder=3)
ax.set_xlabel("энергия за 2 недели, кВт·ч"); ax.set_ylabel("часы дискомфорта (при людях)")
ax.set_title("Компромисс комфорт - энергия (лимит CO2 1000 ppm)"); ax.legend()
save(fig, "05_tradeoff")
plt.show()

# %% [markdown]
# Подписи у точек - параметр стратегии (ppm). Чем ниже и левее точка, тем лучше.

# %%
pts = main[["strategy", "param", "energy_kwh", "discomfort_h"]].copy()
dominated = []
for r in pts.itertuples():
    dominated.append(bool(((pts.energy_kwh <= r.energy_kwh) & (pts.discomfort_h <= r.discomfort_h) &
                           ((pts.energy_kwh < r.energy_kwh) | (pts.discomfort_h < r.discomfort_h))).any()))
pts["на_парето_фронте"] = ~np.array(dominated)
pts.sort_values("energy_kwh").round(1)

# %% [markdown]
# ## Выбор рабочей точки (предварительный)
#
# Правило выбора: среди точек, где дискомфорт не больше 3 часов за 2 недели (около 4 % времени занятий),
# выбирается та, что тратит меньше всего энергии.

# %%
ok = main[main.discomfort_h <= 3.0].sort_values("energy_kwh")
choice = ok.iloc[0]
print("рабочая точка:", choice.strategy, int(choice.param), "|", round(choice.energy_kwh, 1), "кВт·ч |",
      round(choice.discomfort_h, 1), "ч дискомфорта")
print("относительно legacy: энергия", f"{100 * (choice.energy_kwh / lg.energy_kwh - 1):+.1f} %,",
      "дискомфорт", round(lg.discomfort_h, 1), "->", round(choice.discomfort_h, 1), "ч")
ok.head(6).round(1)

# %% [markdown]
# ## Нужна ли D-составляющая
#
# Уставка CO2 850 ppm, Td по CO2 от 0 до 10 минут (D по измерению, с фильтром 5 минут) и Td по температуре 0 или 5 минут.
# `vent_travel` - суммарный ход заслонки: сколько раз она прошла бы путь от 0 до 100 %, это износ привода.

# %%
rows = []
for td_c, td_t in [(0, 0), (2, 0), (5, 0), (10, 0), (0, 5), (5, 5)]:
    rows.append({"Td CO2, мин": td_c, "Td T, мин": td_t,
                 **score(run(PIDStrategy(co2_sp=850, td_c=td_c, td_t=td_t), cond), 1000)})
pid_d = pd.DataFrame(rows)
pid_d.to_csv(ROOT / "results" / "hvac_pid_d.csv", index=False)
pid_d[["Td CO2, мин", "Td T, мин", "energy_kwh", "T_viol_h", "CO2_viol_h", "discomfort_h", "vent_travel"]].round(2)

# %% [markdown]
# D почти ничего не меняет: дискомфорт 2.1 -> 2.0 ч, энергия -0.1 %, зато заслонка ходит на треть больше уже при Td = 2 мин
# и почти втрое больше при 10 мин: D усиливает шум датчика. По температуре D даже вредит, он тормозит прогрев.
# Поэтому в рабочей точке Td = 0.
#
# ## Проверка рабочей точки на новых неделях
#
# Уставка 850 ppm выбрана и оценена на одних и тех же двух неделях, это слишком оптимистично. Поэтому все стратегии с уже
# выбранными настройками прогоняются ещё на трёх парах недель, которых никто не видел: другое расписание, люди и погода.

# %%
fresh = run_fresh()
fresh.to_csv(ROOT / "results" / "hvac_fresh.csv", index=False)
fresh.pivot_table(index="strategy", columns="seed", values=["discomfort_h", "energy_kwh"], sort=False).round(1)

# %%
fm = fresh.groupby("strategy", sort=False)[["energy_kwh", "T_viol_h", "CO2_viol_h", "discomfort_h", "occupied_h"]].mean()
fm["энергия к legacy, %"] = 100 * (fm.energy_kwh / fm.energy_kwh["legacy"] - 1)
fm.round(1)

# %% [markdown]
# Картина поменялась. ПИ с уставкой 850 ppm на новых неделях даёт уже не 2.1, а 4.0 ч дискомфорта, то есть в порог 3 часа
# он не укладывается: уставка была подогнана под две конкретные недели. MPC с целью 1000 ppm держится на 3.1 ч, и он лучше
# ПИ во всех трёх прогонах сразу по двум числам - дискомфорту и энергии, а заслонка у него ходит почти вдвое меньше.
#
# У MPC есть преимущество, которого в жизни не будет: он знает точные параметры комнаты. Поэтому в таблице есть два
# варианта, где объём, расход вентиляции и мощность отопления в его модели неверны на +20 % и -20 %. Результат
# почти не меняется (3.1 ч): прогноз и оценка "по факту" пересчитываются каждые 5 минут и поправляют ошибку.

# %%
day = slice("2026-02-26 07:00", "2026-02-26 21:00")
best_of = {"legacy": ("legacy", None)}
for s in ["threshold", "pid", "mpc"]:
    g = main[(main.strategy == s) & (main.discomfort_h <= main[main.strategy == s].discomfort_h.min() + 1.5)]
    best_of[s] = (s, g.sort_values("energy_kwh").iloc[0].param)
fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
for i, (s, key) in enumerate(best_of.items()):
    df = runs[key][day]
    col = GRAY if s == "legacy" else colors[s]
    axs[0].plot(df.CO2, color=col, label=f"{s} {'' if key[1] is None else int(key[1])}")
    axs[1].plot(df["T"], color=col)
    axs[2].plot(df.u_vent, color=col)
axs[0].axhline(1000, color="#d03b3b", lw=0.8, ls=":")
axs[1].axhspan(20, 24, color="#0ca30c", alpha=0.06, lw=0)
occ_day = cond.occupancy[day]
axs[0].set_ylabel("CO2, ppm"); axs[1].set_ylabel("T, °C"); axs[2].set_ylabel("вентиляция, доля")
axs[0].set_title("26.02: как ведут себя стратегии (люди: " + ", ".join(
    f"{t:%H:%M}" for t in occ_day[(occ_day > 0) & (occ_day.shift() == 0)].index) + ")")
axs[0].legend(ncol=4, fontsize=8)
save(fig, "05_day")
plt.show()

# %% [markdown]
# ## Что будет, если изменить допустимый CO2
#
# Те же прогоны, но дискомфорт считается при лимите 800 и 1200 ppm.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
for ax, lim in zip(axs, [800, 1000, 1200]):
    g0 = sweep[sweep.co2_limit == lim]
    for name, g in g0[g0.strategy != "legacy"].groupby("strategy"):
        g = g.sort_values("energy_kwh")
        ax.plot(g.energy_kwh, g.discomfort_h, marker="o", ms=5, color=colors[name], label=name)
    l = g0[g0.strategy == "legacy"].iloc[0]
    ax.scatter([l.energy_kwh], [l.discomfort_h], marker="s", s=50, color=GRAY, label="legacy")
    ax.set_title(f"лимит CO2 {lim} ppm"); ax.set_xlabel("кВт·ч")
axs[0].set_ylabel("часы дискомфорта"); axs[0].legend(fontsize=8)
save(fig, "05_co2_limit")
plt.show()

# %%
sens = sweep[sweep.strategy != "legacy"].groupby(["co2_limit", "strategy"]).discomfort_h.min().unstack().round(1)
sens.columns.name = "мин. дискомфорт, ч"
sens

# %% [markdown]
# ### Вывод
#
# * **Как сейчас (legacy)** - 33.6 часа дискомфорта за 2 недели из 82 часов занятий. Почти всё - CO2 (29.4 ч):
#   вентиляция по расписанию не знает про полные группы и вечерние мероприятия (26.02 вечером CO2 дошёл до 3500 ppm),
#   а вечером ещё и отопление уходит на 17 °C.
# * Все три новые стратегии при разумных настройках снижают дискомфорт в 10-15 раз при той же энергии.
#   Почти вся энергия - отопление: свежий воздух зимой надо греть. Больше вентиляции = больше энергии.
# * На двух тестовых неделях лучшая точка - PID с уставкой CO2 850 ppm: 1321 кВт·ч (на 0.7 % меньше, чем сейчас) и 2.1 часа дискомфорта.
#   Оставшиеся 2 часа - температура в начале вечерних мероприятий: комнату не успевают нагреть с 17 до 20 °C.
# * **Пороговое правило** хуже: вентиляция работает рывками на 100 %, и при -20 °C на улице приточка выносит больше
#   тепла, чем даёт отопление 10 кВт. 26.02 в 09:00-09:50 температура упала до 18.5 °C.
# * **MPC на прогнозе** на этих же неделях не обогнал PID: 1317 кВт·ч и 3.5 ч против 1321 кВт·ч и 2.1 ч. Зато он устойчивее:
#   при цели от 800 до 1000 ppm дискомфорт держится 2.8-3.5 ч, а у PID при сдвиге уставки на 100 ppm он прыгает с 2.1 до 9.8 ч.
# * **На новых неделях эта устойчивость решает**: MPC 3.1 ч и 1414 кВт·ч, PID 4.0 ч и 1425 кВт·ч (среднее по трём парам недель),
#   сейчас - 35.6 ч и 1447 кВт·ч. Поэтому **рабочий режим - MPC с целью 1000 ppm, а PID 850 - резерв**, когда прогноза нет.
# * D-составляющая не нужна: дискомфорт почти тот же, а заслонка ходит на треть больше.
# * Вариант MPC "только на прогнозе" заметно хуже (5-21 ч): прогноз занижает рост CO2 в полной аудитории,
#   и без поправки по факту MPC недовентилирует. Это то же, что видно в ошибках этапа 3 ("пара идёт").
#
# **Если поменять лимит CO2.** При 1200 ppm все стратегии почти одинаковы (около 2 ч дискомфорта - это уже только
# температура). При 800 ppm никакая стратегия не держит лимит: минимум 22-26 ч, потому что приточки 0.32 м3/с
# на 30-40 человек не хватает физически (на 40 человек при полной вентиляции равновесие около 1030 ppm).
# То есть при строгом лимите нужна не другая логика, а более мощная вентиляция.
#
# Ограничения: уравнения в MPC те же, что и у "реальности"; проверены ошибки параметров ±20 %, но не ошибки самой структуры модели.
# Окна не открывались. Энергия условная: отопление считается как электрическое, без цены по времени суток.
