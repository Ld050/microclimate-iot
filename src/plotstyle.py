"""Единый стиль графиков: фиксированный порядок цветов, тонкие линии, спокойная сетка."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8985"
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.prop_cycle": mpl.cycler(color=C), "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#0b0b0b",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 1.4,
        "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False,
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    })
    FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
