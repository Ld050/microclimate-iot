# %% [markdown]
# # Расширенный трек: Explainable AI
#
# Здесь объясняется прогноз XGBoost из этапа 3: на какие признаки он опирается в целом и почему он выдал
# конкретный прогноз в конкретный момент.
#
# Два способа:
# * **SHAP** - вклад каждого признака в каждый прогноз (в XGBoost считается точно, `pred_contribs=True`).
#   Сумма вкладов + среднее = прогноз;
# * **permutation importance** - насколько растёт ошибка на тесте, если перемешать один признак.
#   Это проверка "на деле", а не по устройству модели.

# %%
import sys, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import setup, save, C, GRAY
from forecast import load, datasets
setup()

d, fcols, _ = load()
models = {v: pickle.load(open(ROOT / "models" / f"xgb_{v}.pkl", "rb")) for v in ["T", "CO2"]}
H = 1   # индекс горизонта: 0 - 15 мин, 1 - 30 мин, 2 - 60 мин

# %%
def shap_values(var, X):
    booster = models[var]["model"].models[H].get_booster()
    return booster.predict(xgb.DMatrix(X, feature_names=fcols), pred_contribs=True)   # последний столбец - bias

sets = {v: datasets(d, fcols, v) for v in ["T", "CO2"]}
shap = {v: shap_values(v, sets[v]["test"][1]) for v in ["T", "CO2"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, v, unit in zip(axs, ["CO2", "T"], ["ppm", "°C"]):
    imp = pd.Series(np.abs(shap[v][:, :-1]).mean(0), index=fcols).sort_values().tail(12)
    ax.barh(imp.index, imp.values, color=C[0] if v == "CO2" else C[1], height=0.7)
    ax.set_title(f"{v} +30 мин: средний |SHAP|, {unit}"); ax.grid(axis="y", visible=False)
save(fig, "07_shap_global")
plt.show()

# %% [markdown]
# Для CO2 главное - скорость роста за последние 5 минут (`CO2_d1`) и движение в комнате (`pir`): модель
# по сути продолжает текущий рост и смотрит, есть ли люди. Дальше идут прошлые значения CO2 (`CO2_lag3`, `CO2_lag6`),
# доля минут с движением и `min_to_slot` (скоро ли пара).
#
# Для температуры на первом месте время суток (`hour_cos`, `hour_sin`) и день недели: температура зависит
# в основном от расписания отопления (06:30 и 18:30). Это совпадает с тем, что модель лучше всего ошибалась
# там, где расписание нарушалось (вечерние мероприятия).

# %%
def permutation_importance(var, n_rep=5, seed=42):
    rng = np.random.default_rng(seed)
    part, X, Y, _ = sets[var]["test"]
    m = models[var]["model"].models[H]
    base = np.sqrt(np.mean((m.predict(X) - Y[:, H]) ** 2))
    out = {}
    for j, f in enumerate(fcols):
        inc = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            inc.append(np.sqrt(np.mean((m.predict(Xp) - Y[:, H]) ** 2)) - base)
        out[f] = np.mean(inc)
    return base, pd.Series(out).sort_values(ascending=False)

perm = {}
for v in ["CO2", "T"]:
    base, s = permutation_importance(v)
    perm[v] = s
    print(f"{v}: RMSE на тесте {base:.3f}; рост RMSE при перемешивании (топ-8):")
    print(s.head(8).round(3).to_string())

# %% [markdown]
# ## Локальное объяснение: один прогноз
#
# Взят момент перед началом пары, когда CO2 ещё низкий: из чего сложился прогноз роста.

# %%
part = sets["CO2"]["test"][0]
cand = part[(part.min_to_slot <= 5) & (part.pir_mean6 > 0.3) & (part.CO2 < 700) & (part.index.dayofweek < 5)]
ts = cand.index[3]
i = part.index.get_loc(ts)
sv = shap["CO2"][i]
contrib = pd.Series(sv[:-1], index=fcols)
top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:10])[::-1]
pred_delta = sv.sum()
fact_delta = sets["CO2"]["test"][2][i, H]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh([f"{k} = {part.loc[ts, k]:.2f}" for k in top.index], top.values,
        color=[C[7] if x > 0 else C[0] for x in top.values], height=0.7)
ax.axvline(0, color=GRAY, lw=0.8)
ax.set_title(f"{ts:%d.%m %H:%M}: прогноз роста CO2 за 30 мин {pred_delta:+.0f} ppm (факт {fact_delta:+.0f})")
ax.set_xlabel("вклад в прогноз изменения, ppm"); ax.grid(axis="y", visible=False)
save(fig, "07_shap_local")
plt.show()
print(f"среднее изменение (bias) {sv[-1]:+.1f} ppm + сумма вкладов {sv[:-1].sum():+.1f} = прогноз {pred_delta:+.1f} ppm")

# %% [markdown]
# 23.02 в 13:35 CO2 ещё около 550 ppm, а модель прогнозирует рост на +204 ppm за 30 минут (на деле было +241).
# Почти весь прогноз дают две вещи: до пары 5 минут (`min_to_slot`, около +90 ppm) и датчик движения уже видит
# людей (`pir` и `pir_mean6`, вместе около +100 ppm). Текущий рост CO2 пока маленький и даже чуть тянет прогноз вниз.
# Такое объяснение можно показывать дежурному: "вентиляцию включили заранее, потому что люди уже заходят и через
# 5 минут начинается пара".
#
# ### Вывод
#
# * SHAP и перестановка признаков дают одну картину: прогноз CO2 держится на скорости роста и присутствии,
#   прогноз температуры - на времени суток и дне недели.
# * Это объясняет ошибки этапа 3: модель не знает, сколько людей придёт, пока они не вошли, и не знает
#   о мероприятиях вне расписания.
# * Объяснение одного прогноза получается понятным человеку, его можно выводить рядом с решением MPC.
#
# Ограничение: SHAP объясняет модель, а не физику. Если признаки связаны между собой (например, `CO2_d1` и `CO2_d3`),
# вклад делится между ними условно.
