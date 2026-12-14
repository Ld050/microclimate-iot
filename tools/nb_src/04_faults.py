# %% [markdown]
# # Этап 4. Обнаружение неисправностей и аномалий датчиков
#
# Тестовые 2 недели (23.02-08.03) из очищенного минутного ряда намеренно портятся. Типы неисправностей:
#
# | Тип | Что вносится | Сколько |
# |---|---|---|
# | залипание (stuck) | значение замирает на 1-4 ч | 6 |
# | дрейф (drift) | плавно уползает на +150...300 ppm или +1...2 °C за 6-12 ч | 4 |
# | смещение (bias) | ступенька +100...200 ppm или ±1.5...2.5 °C на 3-8 ч | 5 |
# | потеря данных (dropout) | узел молчит 10-120 мин | 6 |
# | всплеск (spike) | 1-3 минуты +400...1500 ppm или ±3...8 °C | 15 |
#
# Портятся только основные датчики (SHT31 и SCD30-CO2); встроенный термометр SCD30 остаётся исправным, он используется
# для сверки. Разметка (тип, канал, начало и конец) сохраняется в `results/fault_events.csv`.
#
# Детекторы учатся на train (5 недель без неисправностей), пороги ставятся по val (неделя без неисправностей):
# 99.9-й процентиль оценки аномальности, то есть на нормальных данных примерно 1.4 минуты срабатываний в сутки.

# %%
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import setup, save, C, GRAY, STATUS
from faults import *
setup()
pd.set_option("display.width", 160)

base = load_base()
x, lab, ev = inject(base["test"])
ev.to_csv(ROOT / "results" / "fault_events.csv", index=False)
ev.groupby(["type", "channel"]).agg(событий=("minutes", "size"), минут=("minutes", "sum"))

# %% [markdown]
# ## 4.1 Методы
#
# 1. **Правила** (то, что инженер напишет за день):
#    * нет данных 2 минуты подряд - потеря связи;
#    * выход за физический диапазон;
#    * скачок больше 250 ppm или 1 °C за минуту;
#    * значение не менялось 15 минут (у живого датчика всегда есть шум);
#    * SHT31 и термометр SCD30 расходятся больше чем на 0.8 °C 10 минут подряд;
#    * CO2 вырос на 150 ppm за 15 минут, а движения в комнате не было.
# 2. **z-score** (устойчивый, через медиану и MAD с train): изменение CO2 и T за минуту и расхождение двух термометров.
# 3. **Isolation Forest** по поминутным признакам: уровни, изменения, разброс за 15 минут, присутствие, время суток.
# 4. **Автоэнкодер**: окно 30 минут (CO2, T, расхождение термометров, присутствие), учится восстанавливать
#    нормальную форму ряда; большая ошибка восстановления = аномалия.
#
# Все методы смотрят только в прошлое, поэтому их можно запускать в реальном времени.

# %%
f_tr, f_va, f_te, f_clean = features(base["train"]), features(base["val"]), features(x), features(base["test"])
rules = detect_rules(x, f_te)
z = RobustZ().fit(f_tr)
ifm = fit_iforest(f_tr)
ae = AEDetector().fit(f_tr)
thr = {"zscore": z.score(f_va).quantile(0.999),
       "iforest": iforest_score(ifm, f_va).quantile(0.999),
       "autoencoder": ae.score(f_va).quantile(0.999)}
scores = {"zscore": z.score(f_te), "iforest": iforest_score(ifm, f_te), "autoencoder": ae.score(f_te)}
alarms = {"правила": rules.any(axis=1), **{k: scores[k] > thr[k] for k in scores}}
alarms_clean = {"правила": detect_rules(base["test"], f_clean).any(axis=1),
                "zscore": z.score(f_clean) > thr["zscore"], "iforest": iforest_score(ifm, f_clean) > thr["iforest"],
                "autoencoder": ae.score(f_clean) > thr["autoencoder"]}
print("пороги:", {k: round(float(v), 3) for k, v in thr.items()})

# %% [markdown]
# ## 4.2 Метрики по типам неисправностей
#
# * `найдено событий` - сколько событий получили хотя бы одно срабатывание;
# * `recall` - доля испорченных минут, на которых было срабатывание;
# * `precision`, `F1` - "этот тип против нормы": ложные срабатывания - минуты без неисправности
#   (не ближе 5 минут до начала и 30 минут после конца любой из них);
# * `задержка` - медиана минут от начала неисправности до первого срабатывания.

# %%
per_type, overall = {}, {}
for k, a in alarms.items():
    per_type[k], overall[k] = evaluate(a, lab, ev)
tab = pd.concat(per_type, names=["метод"]).rename(columns={
    "events": "событий", "events_found": "найдено событий", "point_recall": "recall",
    "delay_min_median": "задержка, мин"})
tab.round(3)

# %%
ov = pd.DataFrame(overall).T
ov["ложных минут в сутки (тест без неисправностей)"] = [a.sum() / 14 for a in alarms_clean.values()]
ov.round(3)

# %%
tab.to_csv(ROOT / "results" / "fault_metrics.csv")
ov.to_csv(ROOT / "results" / "fault_overall.csv", index_label="метод")

# %% [markdown]
# **Повтор на 20 раскладках.** В одной раскладке всего 4-6 событий большинства типов, поэтому детекторы (без переобучения)
# прогнаны ещё на 20 случайных раскладках неисправностей. Ниже среднее ± стандартное отклонение.

# %%
detectors = {"правила": lambda x, f: detect_rules(x, f).any(axis=1),
             "zscore": lambda x, f: z.score(f) > thr["zscore"],
             "iforest": lambda x, f: iforest_score(ifm, f) > thr["iforest"],
             "autoencoder": lambda x, f: ae.score(f) > thr["autoencoder"],
             "правила + autoencoder": lambda x, f: detect_rules(x, f).any(axis=1) | (ae.score(f) > thr["autoencoder"])}
per_seed, tot_seed, hits = repeat_injections(base["test"], detectors)
per_seed["found_share"] = per_seed.events_found / per_seed.events
per_seed.to_csv(ROOT / "results" / "fault_metrics_seeds.csv", index=False)
tot_seed.to_csv(ROOT / "results" / "fault_overall_seeds.csv", index=False)
g = per_seed.groupby(["method", "type"])[["found_share", "precision", "point_recall", "F1", "delay_min_median"]]
(g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)).reindex(detectors, level=0)

# %%
tot_seed.groupby("method")[["precision", "recall", "F1", "false_alarm_minutes_per_day"]].agg(["mean", "std"]).round(3).reindex(detectors)

# %% [markdown]
# Дрейф и смещение - отдельно по температуре и по CO2: у температуры есть второй датчик для сверки, у CO2 нет.
# `cover` - доля испорченных минут, на которых метод держал тревогу.

# %%
hits.to_csv(ROOT / "results" / "fault_hits_seeds.csv", index=False)
sel = hits[hits.type.isin(["drift", "bias"]) & hits.method.isin(["правила", "autoencoder", "zscore", "правила + autoencoder"])]
sel.groupby(["type", "channel", "method"]).agg(событий=("found", "size"), найдено=("found", "mean"), cover=("cover", "mean")).round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 3.4))
w = 0.2
for i, k in enumerate(alarms):
    vals = per_type[k].events_found / per_type[k].events
    ax.bar(np.arange(len(TYPES)) + (i - 1.5) * w, vals, width=w - 0.02, color=C[i], label=k)
ax.set_xticks(range(len(TYPES))); ax.set_xticklabels(TYPES); ax.set_ylim(0, 1.05)
ax.set_ylabel("доля найденных событий"); ax.set_title("Какие неисправности находит каждый метод"); ax.legend(ncol=4, fontsize=8)
save(fig, "04_events_found")
plt.show()

# %% [markdown]
# ## 4.3 Примеры срабатываний

# %%
examples = [ev[ev.type == t].iloc[0] for t in ["stuck", "drift", "bias", "dropout"]]
fig, axs = plt.subplots(2, 2, figsize=(12, 6))
for ax, e in zip(axs.flat, examples):
    ch = e.channel if e.channel != "both" else "co2_ppm"
    w = slice(e.start - pd.Timedelta("3h"), e.end + pd.Timedelta("2h"))
    ax.plot(base["test"][ch][w], color=GRAY, lw=1, label="исправный датчик")
    ax.plot(x[ch][w], color=C[0], lw=1.2, label="с неисправностью")
    ax.axvspan(e.start, e.end, color=STATUS["warning"], alpha=0.15, lw=0)
    ymin = ax.get_ylim()[0]
    for j, (k, mk) in enumerate([("правила", "|"), ("autoencoder", "|")]):
        hits = alarms[k][w]
        hits = hits[hits].index
        ax.scatter(hits, np.full(len(hits), ymin + (j + 1) * 0.04 * (ax.get_ylim()[1] - ymin)), marker=mk, s=25,
                   color=C[1] if k == "правила" else C[6], label=k)
    ax.set_title(f"{e.type}, {ch}, {e.start:%d.%m %H:%M}"); ax.tick_params(axis="x", rotation=25)
axs[0, 0].legend(fontsize=7)
save(fig, "04_examples")
plt.show()

# %% [markdown]
# Что видно по таблицам (числа - по 20 раскладкам):
#
# * **Правила** - лучшие по залипанию (найдено всё, F1 0.95, задержка 14 мин) и потере данных (всё, F1 0.99, 1 мин),
#   ложных срабатываний 0.2 минуты в сутки.
# * **z-score** ловит начало любого смещения (ступенька за минуту) и все всплески, но даёт 3.4 ложной минуты в сутки.
# * **Isolation Forest** почти бесполезен (F1 0.05). Он смотрит на каждую минуту отдельно, а залипшее или смещённое
#   значение само по себе обычное. Находит только всплески.
# * **Автоэнкодер** смотрит на окно 30 минут и лучше всех по дрейфу (F1 0.51) и всплескам (0.82).
# * **Связка правила + автоэнкодер** - лучший общий F1: 0.71 против 0.62 у одних правил, при 0.9 ложной минуты в сутки.
# * Одна раскладка обманчива: в основной смещений температуры всего одно из пяти, поэтому F1 правил по смещению там 0.21,
#   а в среднем по 20 раскладкам 0.64.
#
# Главное видно в разбивке по каналу. Смещение температуры правила держат под тревогой 97 % времени, а смещение CO2 - 1 %.
# Причина не в алгоритме: у температуры есть второй датчик для сверки, а у CO2 нет.
#
# Хуже всего находятся медленный дрейф и смещение CO2: форма ряда не меняется, меняется только уровень,
# а сравнить не с чем. Для этого нужен либо второй датчик CO2, либо ежедневная проверка ночного фона из этапа 2
# (она ловит сдвиг за 1-7 суток, а не за минуты).
#
# ## 4.4 Логика оповещений
#
# Сырые срабатывания нельзя сразу слать дежурному: залипание на 2 часа дало бы 120 сообщений. Поэтому:
#
# | Причина | Подтверждение | Серьёзность |
# |---|---|---|
# | потеря данных | 5 мин подряд | warning, через 30 мин - critical |
# | выход за диапазон | 2 мин | critical (такие данные нельзя давать регулятору) |
# | залипание | 15 мин без изменений (уже в правиле) | warning |
# | расхождение термометров | ещё 20 мин после правила | warning |
# | CO2 растёт без людей | 5 мин | warning |
# | автоэнкодер | 10 мин подряд | warning ("проверить датчик") |
# | всплески | одиночный - только в журнал; 3 за час - оповещение | info |
#
# Одно открытое оповещение на причину; закрывается после 15 минут нормы; повторно та же причина - не раньше
# чем через час. Оповещение critical по CO2 или T ещё и переводит управление в безопасный режим (вентиляция по расписанию).

# %%
al = alerts(rules, alarms["autoencoder"])
al_clean = alerts(detect_rules(base["test"], f_clean), alarms_clean["autoencoder"])
per_event, summ = evaluate_alerts(al, ev)
_, summ_clean = evaluate_alerts(al_clean, ev.iloc[:0])
raw_min = int(pd.concat([rules.any(axis=1), alarms["autoencoder"]], axis=1).any(axis=1).sum())
print(f"сырых минут со срабатыванием: {raw_min} -> оповещений: {summ['alerts_total']}")
print("тест с неисправностями:", summ)
print("тест без неисправностей (14 суток):", summ_clean)
al.groupby(["cause", "severity"]).size().rename("оповещений").to_frame()

# %%
per_event.groupby("type").agg(событий=("alerted", "size"), с_оповещением=("alerted", "sum"),
                              задержка_медиана_мин=("delay_min", "median")).round(1)

# %%
per_event[~per_event.alerted]

# %%
al_clean

# %% [markdown]
# ### Вывод
#
# * Ни один метод в одиночку не закрывает все типы. Рабочая связка: правила (потеря данных, залипание, диапазон,
#   расхождение термометров) + автоэнкодер (форма ряда) + ночная проверка фона CO2 раз в сутки.
# * Логика оповещений превратила 2639 минут срабатываний в 30 оповещений, ложных среди них 0. На двух неделях
#   без неисправностей - одно оповещение (залипание 05.03 на месте настоящего 15-минутного обрыва,
#   который был заполнен интерполяцией, так что это скорее артефакт подготовки).
# * Оповещение получили 21 событие из 36: все потери данных и залипания (задержка 5 и 14 мин), 2 из 4 дрейфов,
#   1 из 5 смещений. Одиночные всплески оповещения не дают специально - только запись в журнал.
# * Не поймано: 4 смещения CO2 и 2 дрейфа CO2. Это главная дыра, и на 20 раскладках она подтвердилась.
#
# Ограничение: неисправности внесены вручную, и их форма известна заранее. Реальные сбои бывают смешанные
# (дрейф + шум, залипание на нуле и т.п.), и пороги пришлось бы подбирать заново.
