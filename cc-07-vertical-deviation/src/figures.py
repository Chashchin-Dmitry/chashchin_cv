"""Рисунки для слайдов: вид сбоку, схема dz против перпендикуляра, гистограммы dz.

Читает data/source.txt и results/{cc_dz,python_dz}.txt.
Запуск: uv run src/figures.py  → figures/*.svg
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
A, B, LIM = 0.1, 1.0, 0.05

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
C = ["#2a78d6", "#eb6834"]
CMAP = LinearSegmentedColormap.from_list("bwr_dz", [(0, 0, 1), (1, 1, 1), (1, 0, 0)])
NORM = Normalize(-LIM, LIM)

plt.rcParams.update({
    "font.family": "PT Sans", "font.size": 12,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "path",
})


def load(path):
    with open(path) as f:
        names = f.readline().lstrip("/").split()
    data = np.loadtxt(path, comments="//")
    return {n: data[:, i] for i, n in enumerate(names)}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


src = load(ROOT / "data" / "source.txt")
x, z = src["X"], src["Z"]
dz = z - (A * x + B)

# --- (а) вид сбоку X–Z ---
fig, ax = plt.subplots(figsize=(7.2, 4.6))
xs = np.array([0, 5])
ax.plot(xs, A * xs + B, color=INK, lw=1.5, zorder=2, label="плоскость z = 0.1x + 1")
sc = ax.scatter(x, z, c=dz, cmap=CMAP, norm=NORM, s=26, edgecolors="#6d6c67",
                linewidths=0.5, zorder=3)
cb = fig.colorbar(sc, ax=ax, pad=0.02, ticks=[-LIM, 0, LIM])
cb.set_label("dz, м")
cb.outline.set_visible(False)
ax.set_xlabel("X, м")
ax.set_ylabel("Z, м")
ax.set_xlim(-0.1, 5.1)
ax.legend(loc="upper left", frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "side_view.svg", transparent=True)
plt.close(fig)

# --- (б) схема: вертикальное отклонение против перпендикуляра ---
# Наклон для наглядности сильнее (a = 0.5), формулы — общие.
a = 0.5
fig, ax = plt.subplots(figsize=(6.0, 4.4))
xx = np.array([0, 6])
ax.plot(xx, a * xx, color=INK, lw=2)
P = np.array([2.6, a * 2.6 + 1.6])                  # точка над плоскостью
foot_v = np.array([P[0], a * P[0]])                 # по вертикали
n = np.array([-a, 1]) / np.hypot(a, 1)              # единичная нормаль
dist = (P[1] - a * P[0]) / np.hypot(a, 1)
foot_n = P - dist * n
ax.plot(*zip(P, foot_v), color=C[1], lw=2.5)
ax.plot(*zip(P, foot_n), color=C[0], lw=2.5, ls=(0, (5, 3)))
ax.scatter(*P, s=90, color=INK, zorder=5)
ax.annotate("точка (x, z)", P, xytext=(10, 8), textcoords="offset points", fontsize=13)
ax.annotate("dz — по вертикали", (P[0], (P[1] + foot_v[1]) / 2), xytext=(-12, -4), ha="right",
            textcoords="offset points", color=C[1], fontsize=13)
ax.annotate("d — по нормали\nd = dz / sqrt(1 + a²)", ((P[0] + foot_n[0]) / 2, (P[1] + foot_n[1]) / 2),
            xytext=(18, 22), textcoords="offset points", color=C[0], fontsize=13)
ax.annotate("плоскость z = a·x + b", (5.0, a * 5.0), xytext=(-30, -34),
            textcoords="offset points", color=INK2, fontsize=12)
ax.set_aspect("equal")
ax.set_xlim(0, 6)
ax.set_ylim(-0.4, 4.0)
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "vertical_vs_normal.svg", transparent=True)
plt.close(fig)

# --- (в) гистограммы dz обеих реализаций ---
cc = load(ROOT / "results" / "cc_dz.txt")["dz"]
py = load(ROOT / "results" / "python_dz.txt")["dz"]
bins = np.linspace(-0.0625, 0.0625, 6)              # центры −0.05, −0.025, 0, 0.025, 0.05
fig, ax = plt.subplots(figsize=(6.4, 3.8))
w = 0.008
centers = (bins[:-1] + bins[1:]) / 2
for k, (vals, lab) in enumerate([(cc, "CloudCompare"), (py, "Python")]):
    h, _ = np.histogram(vals, bins)
    ax.bar(centers + (k - 0.5) * (w + 0.001), h, width=w, color=C[k], label=lab)
    for c_, v in zip(centers, h):
        if v:
            ax.annotate(str(v), (c_ + (k - 0.5) * (w + 0.001), v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=10, color=INK2)
ax.set_xticks([-0.05, 0, 0.05])
ax.set_xlabel("dz, м")
ax.set_ylabel("число точек")
ax.set_ylim(0, 140)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "dz_hist.svg", transparent=True)
plt.close(fig)

print("figures:", *sorted(p.name for p in OUT.glob("*.svg")))
