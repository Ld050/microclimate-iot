"""Сводные рисунки итогового отчёта по готовым results/*.csv."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from plotstyle import C, GRAY, save, setup  # noqa: E402

setup()
RES = ROOT / "results"
SUB = "CO₂"

# ---------------------------------------------------------------- компромисс и новые недели
hv = pd.read_csv(RES / "hvac_sweep.csv")
hv = hv[hv.co2_limit == 1000]
fr = pd.read_csv(RES / "hvac_fresh.csv")
col = {"threshold": C[0], "pid": C[1], "mpc": C[2]}
name = {"threshold": "порог", "pid": "ПИ", "mpc": "MPC"}
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.35, 1]})
off = {("pid", 850): (-8, -14), ("pid", 750): (0, -14), ("pid", 650): (0, -14), ("mpc", 1000): (-12, 8),
       ("mpc", 900): (-4, 8), ("mpc", 800): (0, -14), ("threshold", 900): (8, 7), ("threshold", 800): (0, 8),
       ("threshold", 700): (-4, 8)}
for s in ("threshold", "pid", "mpc"):
    g = hv[hv.strategy == s].sort_values("energy_kwh")
    a.plot(g.energy_kwh, g.discomfort_h, marker="o", ms=5, color=col[s], label=name[s])
    for r in g.itertuples():
        if r.discomfort_h < 36 and (s, int(r.param)) not in {("mpc", 950), ("mpc", 850), ("pid", 550)}:
            a.annotate(int(r.param), (r.energy_kwh, r.discomfort_h), textcoords="offset points",
                       xytext=off.get((s, int(r.param)), (5, 5)), fontsize=8, color=col[s])
lg = hv[hv.strategy == "legacy"].iloc[0]
a.scatter(lg.energy_kwh, lg.discomfort_h, marker="s", s=55, color=GRAY, label="как сейчас", zorder=3)
a.set_ylim(-1.5, 36)
a.set_xlim(1235, 1530)
a.set_xlabel("энергия за 2 недели, кВт·ч")
a.set_ylabel("дискомфорт, ч")
a.legend(fontsize=9)
a.set_title("Тестовые недели, все настройки")
base = fr[fr.strategy == "legacy"].set_index("seed").energy_kwh
for s, c, n in [("threshold 900", C[0], "порог 900"), ("pid 850", C[1], "ПИ 850"), ("mpc 1000", C[2], "MPC 1000")]:
    g = fr[fr.strategy == s]
    x = 100 * (g.energy_kwh.to_numpy() / base.reindex(g.seed).to_numpy() - 1)
    b.scatter(x, g.discomfort_h, s=38, color=c, alpha=0.45, lw=0)
    b.scatter(x.mean(), g.discomfort_h.mean(), s=110, color=c, marker="D", label=f"{n}: {g.discomfort_h.mean():.1f} ч", zorder=3)
b.axvline(0, color=GRAY, lw=0.8, ls=":")
b.set_ylim(0, 13)
b.set_xlabel("энергия к «как сейчас», %")
b.set_ylabel("дискомфорт, ч")
b.set_title("Новые недели: 3 прогона и среднее (ромб)")
b.legend(fontsize=9, loc="upper left")
save(fig, "09_tradeoff_fresh")

# ---------------------------------------------------------------- где слепые зоны детекторов
h = pd.read_csv(RES / "fault_hits_seeds.csv")
h = h[h.method == "правила + autoencoder"]
rows = [("stuck", "залипание"), ("bias", "смещение"), ("drift", "дрейф")]
fig, ax = plt.subplots(figsize=(8, 2.5))
for j, (ch, lab, c) in enumerate([("temp_c", "температура (есть второй датчик)", C[1]), ("co2_ppm", f"{SUB} (датчик один)", C[0])]):
    v = [100 * h[(h.type == t) & (h.channel == ch)].cover.mean() for t, _ in rows]
    y = np.arange(3) + (j - 0.5) * 0.36
    ax.barh(y, v, height=0.32, color=c, label=lab)
    for yy, vv in zip(y, v):
        ax.text(vv + 1, yy, f"{vv:.0f} %", va="center", fontsize=9)
ax.set_yticks(range(3))
ax.set_yticklabels([n for _, n in rows])
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xlabel("доля испорченных минут, когда держится тревога (правила + автоэнкодер)")
ax.grid(axis="y", visible=False)
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2)
save(fig, "09_fault_channels")
