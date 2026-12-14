# %% [markdown]
# # Этап 2. Сбор и предобработка данных
#
# Данные: 8 недель (12.01-08.03.2026) с узла аудитории A101, шаг 1 минута. Их сделал `src/generate_dataset.py`
# тем же кодом, что и узел в MQTT (прогонять 8 недель через брокер в реальном времени незачем).
# Генератор специально портит данные так, как это бывает в жизни: обрывы Wi-Fi, одиночные потери пакетов,
# всплески CO2, ошибки датчиков и медленный дрейф CO2-сенсора.
#
# Плюс симулятора: есть "правда" (`truth_A101.csv`), поэтому любой метод очистки можно проверить числом.
# В реальной системе такой правды нет, там проверяли бы по эталонному прибору.

# %%
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import setup, save, C, GRAY
from prep import *
setup()
pd.set_option("display.width", 140)

raw = load_raw("A101")
truth = load_truth("A101")
events = json.loads((RAW / "events_A101.json").read_text(encoding="utf-8"))

# %% [markdown]
# ## 2.1 Структура данных

# %%
fields = pd.DataFrame([
    ("ts", "время измерения (локальное, NTP на узле)", "-", "1 мин"),
    ("node", "идентификатор узла", "-", ""),
    ("seq", "порядковый номер сообщения, растёт на 1", "-", ""),
    ("temp_c", "температура, SHT31 (основной)", "°C", "1 мин"),
    ("temp2_c", "температура, встроенный датчик SCD30 (сверка)", "°C", "1 мин"),
    ("rh_pct", "относительная влажность, SHT31", "%", "1 мин"),
    ("co2_ppm", "CO2, SCD30, медиана 3 чтений", "ppm", "1 мин"),
    ("pir", "было ли движение за минуту", "0/1", "1 мин"),
    ("rssi_dbm", "уровень Wi-Fi сигнала", "дБм", "1 мин"),
], columns=["поле", "что это", "единицы", "частота"])
fields

# %%
print("минут в периоде:", len(raw), "| пришло сообщений:", int((~raw.lost).sum()),
      "| потеряно:", int(raw.lost.sum()), f"({100 * raw.lost.mean():.2f} %)")
raw[["temp_c", "temp2_c", "rh_pct", "co2_ppm", "pir", "rssi_dbm"]].describe().T.round(2)

# %% [markdown]
# Уже по таблице видно мусор: минимум температуры -45 °C и минимум CO2 0 ppm. Это не погода,
# это ошибки датчиков (ниже разберём).
#
# ## 2.2 Пропуски
#
# Пропуск находится по разрыву в `seq` (на сетке минут - пустая строка). Ниже видно, какой длины бывают разрывы.

# %%
gap_id = (raw.lost != raw.lost.shift()).cumsum()
gaps = raw[raw.lost].groupby(gap_id[raw.lost]).size()
print("число разрывов:", len(gaps))
print(gaps.value_counts().sort_index().rename("сколько раз").to_frame().T)
print("длинные разрывы (> 10 мин):")
long_gaps = [(raw[raw.lost & (gap_id == g)].index[0], n) for g, n in gaps.items() if n > 10]
for st, n in long_gaps:
    print(f"  {st}  {n} мин")

# %% [markdown]
# Одиночные потери (1-2 минуты) - их большинство, и пять долгих обрывов от 15 минут до 5 часов.
#
# **Сравнение методов заполнения.** Чтобы сравнить честно, в кусках, где данные есть, искусственно
# вырезаются дырки разной длины, и проверяется, насколько заполнение отличается от того, что было на самом деле.
# Три метода: предыдущее значение (ffill), линейная интерполяция и "сезонный" - то же время неделю назад
# с поправкой уровня.

# %%
cl, masks = clean(raw)          # сначала убираем мусор, см. 2.4
rng = np.random.default_rng(42)
rows = []
for L in [5, 30, 120, 360]:
    starts = rng.choice(np.arange(8 * 1440, len(cl) - L - 1), 60, replace=False)
    for c, unit in [("co2_ppm", "ppm"), ("temp_c", "°C")]:
        x = cl[c].copy()
        m = pd.Series(False, index=x.index)
        for s0 in starts:
            m.iloc[s0:s0 + L] = True
        m &= x.notna()
        for meth in ["ffill", "linear", "seasonal"]:
            f = impute(x.mask(m), meth)
            rows.append({"длина дырки, мин": L, "ряд": c, "метод": meth, "MAE": (f[m] - x[m]).abs().mean()})
imp = pd.DataFrame(rows).pivot_table(index=["ряд", "длина дырки, мин"], columns="метод", values="MAE").round(2)
imp

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, c in zip(axs, ["co2_ppm", "temp_c"]):
    t = imp.loc[c]
    for i, meth in enumerate(["ffill", "linear", "seasonal"]):
        ax.plot(t.index, t[meth], marker="o", ms=5, color=C[i], label=meth)
    ax.set_xscale("log"); ax.set_xticks(t.index); ax.set_xticklabels(t.index)
    ax.set_xlabel("длина пропуска, мин"); ax.set_title(f"Ошибка заполнения {c} (MAE)")
axs[0].legend()
save(fig, "02_imputation")
plt.show()

# %% [markdown]
# На коротких дырках (5 мин) все методы близки: ошибка CO2 11-19 ppm, это почти шум датчика.
# Чем длиннее дырка, тем сильнее отстаёт ffill: на 2 часах у CO2 ошибка 111 ppm против 46 у интерполяции.
# Для температуры на длинных дырках (2-6 ч) лучше всех "сезонный" метод: 0.23 °C против 0.70 у интерполяции,
# потому что температура каждый день идёт по одному расписанию отопления. У CO2 так не выходит:
# пары и число людей каждый раз разные.
#
# Что выбрано: для офлайн-анализа – линейная интерполяция до 60 минут, длинные дырки остаются пустыми.
# Для прогноза в реальном времени интерполяция нельзя (она знает значение после дырки), там ffill не дальше 15 минут.

# %% [markdown]
# ## 2.3 Шум и сглаживание
#
# Несколько фильтров сравниваются по тому, насколько они приближают показания к правде. Для CO2 надо учесть,
# что сам датчик инерционный (постоянная времени 90 с), поэтому даже идеальный фильтр не догонит правду на фронтах.

# %%
day = slice("2026-01-15 07:00", "2026-01-15 19:00")
filters = {
    "сырые": lambda s: s,
    "скользящее среднее 5 мин": lambda s: s.rolling(5, min_periods=1).mean(),
    "скользящая медиана 5 мин": lambda s: s.rolling(5, min_periods=1).median(),
    "EWMA, alpha=0.3": lambda s: s.ewm(alpha=0.3).mean(),
    "центрир. среднее 5 мин (офлайн)": lambda s: s.rolling(5, center=True, min_periods=1).mean(),
}
rows = []
co2_ref = truth.CO2_true
for name, f in filters.items():
    tt = f(cl.temp_c.interpolate(limit=60))
    cc = f(cl.co2_ppm.interpolate(limit=60))
    rows.append({"фильтр": name,
                 "RMSE T, °C": np.sqrt(((tt - truth.T_true - 0.05) ** 2).mean()),
                 "RMSE CO2, ppm (1-я неделя, дрейф мал)": np.sqrt(((cc - co2_ref)["2026-01-12":"2026-01-18"] ** 2).mean())})
smooth_tab = pd.DataFrame(rows).set_index("фильтр").round(3)
smooth_tab

# %%
fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
axs[0].plot(raw.temp_c[day], color=GRAY, lw=0.8, label="сырые")
axs[0].plot(cl.temp_c[day].rolling(5, min_periods=1).mean(), color=C[0], label="скользящее среднее 5 мин")
axs[0].plot(truth.T_true[day] + 0.05, color=C[1], lw=1, ls="--", label="правда")
axs[0].set_ylabel("°C"); axs[0].set_title("Температура 15.01, до и после сглаживания"); axs[0].legend(ncol=3, fontsize=8)
axs[1].plot(raw.co2_ppm[day], color=GRAY, lw=0.8, label="сырые")
axs[1].plot(cl.co2_ppm[day].rolling(5, min_periods=1).mean(), color=C[0], label="скользящее среднее 5 мин")
axs[1].plot(co2_ref[day], color=C[1], lw=1, ls="--", label="правда")
axs[1].set_ylabel("ppm"); axs[1].set_title("CO2 15.01"); axs[1].legend(ncol=3, fontsize=8)
save(fig, "02_smoothing")
plt.show()

# %% [markdown]
# Неожиданный результат: фильтры "по прошлому" (скользящее среднее, медиана, EWMA) на минутных данных ничего
# не улучшают, а CO2 даже портят: 20-22 ppm против 15.7 у сырых. Шум датчика маленький (у CO2 уже стоит медиана
# 3 чтений на узле), а фильтр по прошлому запаздывает на фронтах, когда люди входят и CO2 растёт на 30 ppm/мин.
# Центрированное среднее (смотрит на 2 минуты вперёд) снижает ошибку в 2 раза (T 0.024 °C, CO2 11.3 ppm),
# но в реальном времени его не сделать. Поэтому для моделей взято просто среднее за 5 минут: это и сглаживание,
# и сжатие данных в 5 раз.
#
# ## 2.4 Выбросы
#
# Два вида:
# 1. **Невозможные значения**: T = -45 °C (так SHT31 отдаёт сырой 0 при ошибке CRC) и CO2 = 0 (SCD30 после
#    перезагрузки, пока не прогрелся). Ловятся проверкой диапазона.
# 2. **Всплески CO2**: кто-то подышал прямо на датчик, +300...+1200 ppm на одну минуту. Ловятся фильтром
#    Хампеля: точка - выброс, если отличается от медианы 7 соседних минут больше чем на 5 MAD (и не меньше 150 ppm).
#
# Генератор записал, где он вставил всплески, поэтому можно проверить детектор.

# %%
spk_true = pd.to_datetime(events["co2_spikes"])
det = masks[("spike", "co2_ppm")]
tp = int(det.reindex(spk_true).fillna(False).sum())
print("невозможные значения:", masks["invalid"].sum().to_dict())
print(f"всплески CO2: найдено {int(det.sum())}, из них настоящих {tp} из {len(spk_true)}, ложных {int(det.sum()) - tp}")
print("всплески температуры:", int(masks[("spike", "temp_c")].sum()))
cl_causal, masks_causal = clean(raw, causal=True)
det_c = masks_causal[("spike", "co2_ppm")]
tp_c = int(det_c.reindex(spk_true).fillna(False).sum())
print(f"каузальный Хампель (только прошлое): найдено {int(det_c.sum())}, настоящих {tp_c}, ложных {int(det_c.sum()) - tp_c}")

# %%
i0 = spk_true[3]
w = slice(i0 - pd.Timedelta("40min"), i0 + pd.Timedelta("40min"))
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(raw.co2_ppm[w], color=GRAY, label="сырые")
ax.plot(cl.co2_ppm[w], color=C[0], label="после очистки")
ax.scatter([i0], [raw.co2_ppm[i0]], color=C[7], s=40, zorder=3, label="найденный всплеск")
ax.set_title(f"Всплеск CO2 {i0:%d.%m %H:%M}"); ax.set_ylabel("ppm"); ax.legend(fontsize=8)
save(fig, "02_spike")
plt.show()

# %% [markdown]
# Проверка диапазона нашла 3 ошибки SHT31 (-45 °C) и 3 нуля CO2 после перезагрузки. Хампель нашёл все 25
# вставленных всплесков CO2 и не дал ни одной ложной метки. Обычный рост CO2 на паре плавный, поэтому
# с всплеском он не путается. Версия "только по прошлому" нашла те же 25 и ещё 2 ложных. В данных
# этого генератора всплески легко отличить; на реальном датчике ложных было бы больше.
#
# ## 2.5 Дрейф CO2-датчика
#
# NDIR-сенсоры со временем "уползают". Проверить это без эталона можно по ночам: в пустой аудитории к утру
# CO2 опускается почти до уличного (~420 ppm). Берётся медиана CO2 с 03:00 до 05:00 в ночи без движения.
# После вечерних мероприятий комната за ночь не успевает проветриться, поэтому важна не каждая ночь,
# а минимум за последние 7 ночей.

# %%
bl = nightly_baseline(cl.co2_ppm, cl.pir)
env = bl.baseline.rolling(7, min_periods=3).min()
x_days = (env.dropna().index - bl.index[0]).days
slope, icpt = np.polyfit(x_days, env.dropna(), 1)
true_bl = nightly_baseline(truth.CO2_true, cl.pir)
print(f"ночей с данными: {len(bl)}; рост ночного минимума: {slope:.2f} ppm/сутки "
      f"(в генераторе заложено {events['co2_drift_ppm_per_day']})")

co2_dc = drift_correction(cl.co2_ppm, bl)
weeks = [("2026-01-12", "2026-01-18"), ("2026-01-26", "2026-02-01"), ("2026-02-09", "2026-02-15"),
         ("2026-02-23", "2026-03-01"), ("2026-03-02", "2026-03-08")]
drift_tab = pd.DataFrame({f"{a[5:]}..{b[5:]}": {"смещение до поправки, ppm": (cl.co2_ppm - truth.CO2_true)[a:b].mean(),
                                                "смещение после поправки, ppm": (co2_dc - truth.CO2_true)[a:b].mean()}
                          for a, b in weeks}).round(1)
drift_tab

# %%
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(bl.index, bl.baseline, "o", ms=4, color=GRAY, label="ночной фон (каждая ночь)")
ax.plot(env.index, env, color=C[0], label="минимум за 7 ночей")
ax.plot(true_bl.index, true_bl.baseline.rolling(7, min_periods=3).min(), color=C[1], ls="--", label="то же по правде")
ax.axhline(420, color=GRAY, lw=0.8, ls=":")
ax.set_ylim(380, 800); ax.set_ylabel("ppm"); ax.set_title("Ночной фон CO2: признак дрейфа"); ax.legend(fontsize=8)
save(fig, "02_drift")
plt.show()

# %% [markdown]
# По ночам видно, что фон CO2 растёт примерно на 1.7 ppm в сутки (в генераторе было 1.8), за 8 недель это около 95 ppm.
# Правда (оранжевая линия) всё время у 420, то есть растёт не воздух, а показания датчика.
# Поправка вычитает этот сдвиг, используя только прошлые ночи. Смещение относительно правды
# упало с 94 до 10 ppm на последней неделе. Остаток 10 ppm - это отставание: оценка обновляется раз в сутки
# по минимуму за неделю, а дрейф за это время успевает ещё подрасти.
#
# ## 2.6 Итоговые ряды
#
# Делаются две версии.
#
# * **Офлайн-версия, 1 мин** - для анализа и как "нормальные" данные на этапе 4: центрированный Хампель,
#   поправка дрейфа, линейная интерполяция пропусков до 60 минут, длинные дырки остаются пустыми.
# * **Онлайн-версия, 5 мин** - для прогнозов. Здесь можно использовать только прошлое: Хампель по прошлым
#   минутам, ffill не дальше 15 минут, среднее за 5 минут (оно же и сглаживание). Линейная интерполяция тут
#   запрещена: она берёт значение после дырки, то есть из будущего, и прогноз на тесте был бы нечестно хорошим.

# %%
off = cl.copy()
off["co2_ppm"] = co2_dc
off["imputed"] = off[["temp_c", "co2_ppm"]].isna().any(axis=1)
for c in ["temp_c", "temp2_c", "rh_pct", "co2_ppm"]:
    off[c] = off[c].interpolate("time", limit=60, limit_area="inside")
off["pir"] = off["pir"].fillna(0)
PROC.mkdir(parents=True, exist_ok=True)
off.to_parquet(PROC / "A101_1min_offline.parquet")

on = cl_causal.copy()
on["co2_ppm"] = drift_correction(on["co2_ppm"], nightly_baseline(on["co2_ppm"], on["pir"]))
valid_minute = on[["temp_c", "co2_ppm"]].notna().all(axis=1)
for c in ["temp_c", "temp2_c", "rh_pct", "co2_ppm", "pir"]:
    on[c] = on[c].ffill(limit=15)
d5 = resample_5min(on)
observed5 = valid_minute.resample("5min").sum() >= 3      # в 5-минутке минимум 3 настоящих измерения
t_out5 = truth.T_out.resample("5min").mean()               # уличная температура с погодного сервиса
feats = make_features(d5, t_out5)
targs = make_targets(d5, observed5)
data5 = feats.join(targs)
data5["observed"] = observed5
parts = split(data5)
for k, v in parts.items():
    v = v.assign(split=k)
    parts[k] = v
data5 = pd.concat(parts.values())
data5.to_parquet(PROC / "A101_5min.parquet")
print("признаков:", feats.shape[1], "| целей:", targs.shape[1])
pd.DataFrame({k: {"с": v.index[0], "по": v.index[-1], "строк": len(v),
                  "строк с полными целями": int(v[targs.columns].notna().all(axis=1).sum())}
              for k, v in parts.items()}).T

# %%
desc = off[["temp_c", "rh_pct", "co2_ppm"]].describe().T
desc["пусто после очистки"] = off[["temp_c", "rh_pct", "co2_ppm"]].isna().sum()
desc.round(2)

# %% [markdown]
# ### До и после очистки
#
# Слева - отрезок, где есть и обрыв связи, и мусор; справа - последняя неделя, где накопился дрейф.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
t0 = pd.Timestamp(events["sht31_crc"][0])
w = slice(t0 - pd.Timedelta("90min"), t0 + pd.Timedelta("90min"))
axs[0].plot(raw.temp_c[w], color=GRAY, label="до"); axs[0].plot(off.temp_c[w], color=C[0], label="после")
axs[0].set_title(f"Ошибка SHT31, {t0:%d.%m}, °C"); axs[0].legend(fontsize=8)
out_ev = next(o for o in events["outages"] if o["minutes"] == 40)
t0 = pd.Timestamp(out_ev["start"])
w = slice(t0 - pd.Timedelta("2h"), t0 + pd.Timedelta("3h"))
axs[1].plot(off.co2_ppm[w], color=C[0], label="после (линейная интерполяция)")
axs[1].plot(raw.co2_ppm[w], color=GRAY, label="до")
axs[1].axvspan(t0, t0 + pd.Timedelta(minutes=out_ev["minutes"]), color=C[3], alpha=0.15, lw=0)
axs[1].set_title(f"Обрыв связи 40 мин, {t0:%d.%m}, CO2, ppm"); axs[1].legend(fontsize=8)
w = slice("2026-03-05", "2026-03-06 12:00")
axs[2].plot(raw.co2_ppm[w], color=GRAY, label="до"); axs[2].plot(off.co2_ppm[w], color=C[0], label="после поправки дрейфа")
axs[2].plot(truth.CO2_true[w], color=C[1], ls="--", lw=1, label="правда")
axs[2].set_title("Дрейф CO2 на 8-й неделе, ppm"); axs[2].legend(fontsize=8)
for a in axs:
    a.tick_params(axis="x", rotation=30)
save(fig, "02_before_after")
plt.show()

# %% [markdown]
# ### Признаки (шаг 5 минут)
#
# | Группа | Признаки | Зачем |
# |---|---|---|
# | текущие значения | `T`, `CO2`, `RH` | от них считается изменение |
# | лаги | `*_lag1,2,3,6,12` (5, 10, 15, 30, 60 мин назад) | динамика за последний час |
# | разности | `*_d1`, `*_d3` (за 5 и 15 мин) | скорость роста/падения |
# | скользящие статистики | `*_mean12`, `*_std12` (за 60 мин) | уровень и "неспокойность" |
# | присутствие | `pir`, `pir_mean6`, `pir_mean12` | доля минут с движением за 5/30/60 мин |
# | календарь | `hour_sin`, `hour_cos`, `dow`, `weekend`, `min_to_slot` | суточный ход, выходные, минут до начала пары по сетке звонков |
# | погода | `T_out` | уличная температура (в реальности - с погодного API) |
#
# Нормализация (StandardScaler) делается внутри моделей на этапе 3 и обучается только на train,
# чтобы среднее и разброс теста не попали в обучение.
#
# Разбиение хронологическое: 5 недель обучение, 1 неделя валидация, 2 недели тест. Последний час обучения и
# валидации выброшен: иначе цель "через 60 минут" у последних строк лежала бы уже в следующей части.

# %%
fig, axs = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
for ax, c, unit in zip(axs, ["temp_c", "co2_ppm", "rh_pct"], ["°C", "ppm", "%"]):
    for k, col in zip(["train", "val", "test"], [C[0], C[3], C[1]]):
        part = data5[data5.split == k]
        ax.plot(part.index, d5.loc[part.index, c], color=col, lw=0.6, label=k)
    ax.set_ylabel(unit)
axs[0].set_title("Очищенные ряды (5 мин) и разбиение"); axs[0].legend(ncol=3, fontsize=8)
save(fig, "02_split")
plt.show()

# %% [markdown]
# ### Вывод
#
# * Потеряно 1.56 % минут: 625 одиночных потерь и 5 обрывов (15 мин - 5 ч). Длинные дыры не заполняются выдумкой.
# * Мусор (6 невозможных значений и 25 всплесков) удалён, по разметке генератора найдено всё.
# * Дрейф CO2 найден по ночному фону и вычтен, смещение с 94 ppm стало около 10.
# * Сглаживание по прошлому на минутных данных бесполезно; для моделей взяты средние за 5 минут.
# * 39 признаков только из прошлого, 6 целей (T и CO2 через 15/30/60 мин). Цель пустая, если в будущем был пропуск.
# * Разбиение по времени: train 10068 строк (5 недель), val 2004 (1 неделя), test 4032 (2 недели).
#
# Ограничение: проверять очистку по "правде" можно только в симуляторе. Насколько эти пороги
# подойдут к живому датчику, отсюда не узнать.
