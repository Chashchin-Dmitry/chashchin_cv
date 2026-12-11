"""Рисунки для слайдов: вид сбоку, схема dz против перпендикуляра, гистограммы dz и 2D/3D-визуализации.

Читает data/source.txt и results/{cc_dz,cc_dz_rgb,python_dz}.txt.
Запуск: uv run src/figures.py  → figures/*.svg и figures/*.png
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

# --- (г) визуализация реального экспорта CloudCompare (cc_dz_rgb.txt, вид FRONT) ---
cc_rgb = load(ROOT / "results" / "cc_dz_rgb.txt")
rgb_colors = np.column_stack([cc_rgb["R"], cc_rgb["G"], cc_rgb["B"]]) / 255.0

fig, ax = plt.subplots(figsize=(5.4, 4.3))
fig.patch.set_facecolor("#1d222b")
ax.set_facecolor("#1d222b")
ax.plot(xs, A * xs + B, color="#aeb7c4", lw=1.2, ls="--", zorder=2, label="z = 0.1x + 1")
ax.scatter(
    cc_rgb["X"],
    cc_rgb["Z"],
    c=rgb_colors,
    s=26,
    edgecolors="#3a4250",
    linewidths=0.45,
    zorder=3,
)
sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, pad=0.03, fraction=0.046, ticks=[-LIM, 0, LIM])
cb.set_label("dz, м", color="#e6eaf0", fontsize=10)
cb.ax.yaxis.set_tick_params(color="#aeb7c4", labelcolor="#e6eaf0", labelsize=9)
cb.outline.set_visible(False)

ax.set_title("CloudCompare export (cc_dz_rgb.txt) · FRONT", color="#f2f4f8", fontsize=11, fontweight="bold", pad=8)
ax.set_xlabel("X, м", color="#cbd2dc", fontsize=10)
ax.set_ylabel("Z, м", color="#cbd2dc", fontsize=10)
ax.set_xlim(-0.1, 5.1)
ax.tick_params(colors="#aeb7c4", labelsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#4b5563")
ax.grid(color="#2e3644", lw=0.7)
ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, labelcolor="#cbd2dc", fontsize=9)
fig.text(
    0.47,
    0.015,
    f"SF: X_coord [{cc_rgb['X_coord'].min():.2f}..{cc_rgb['X_coord'].max():.2f}] -> a_X -> plane_z -> dz [{cc_rgb['dz'].min():+.3f}..{cc_rgb['dz'].max():+.3f}] м",
    ha="center",
    color="#9aa4b2",
    fontsize=7.8,
)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(OUT / "cc_export_view.png", dpi=220, facecolor=fig.get_facecolor())
plt.close(fig)

# --- (д) 3D-визуализация расчёта Python (python_dz.txt) ---
py_tbl = load(ROOT / "results" / "python_dz.txt")
py_rmse = float(np.sqrt(np.mean(py_tbl["dz"] ** 2)))

fig = plt.figure(figsize=(5.4, 4.3))
fig.patch.set_facecolor("#fbfaf7")
ax3 = fig.add_subplot(111, projection="3d")
ax3.set_facecolor("#fbfaf7")
gx, gy = np.meshgrid(np.linspace(0, 5, 10), np.linspace(0, 5, 10))
gz = A * gx + B
ax3.plot_surface(gx, gy, gz, color="#9a9a9a", alpha=0.22, edgecolor="none")
sc3 = ax3.scatter(
    py_tbl["X"],
    py_tbl["Y"],
    py_tbl["Z"],
    c=py_tbl["dz"],
    cmap=CMAP,
    norm=NORM,
    s=22,
    edgecolors="#52514e",
    linewidths=0.35,
    depthshade=False,
)
cb3 = fig.colorbar(sc3, ax=ax3, pad=0.14, shrink=0.72, ticks=[-LIM, 0, LIM])
cb3.set_label("dz, м", fontsize=9.5, color=INK2)
cb3.ax.tick_params(labelsize=8.5, colors=INK2)
cb3.outline.set_visible(False)

ax3.view_init(elev=18, azim=-58)
ax3.set_xlim(0, 5)
ax3.set_ylim(0, 5)
ax3.set_zlim(0.9, 1.6)
ax3.set_xlabel("X, м", fontsize=9, labelpad=4)
ax3.set_ylabel("Y, м", fontsize=9, labelpad=4)
ax3.set_zlabel("Z, м", fontsize=9, labelpad=4)
ax3.tick_params(labelsize=8)
ax3.set_title(f"Python (python_dz.txt) · 3D, RMSE = {py_rmse:.6f} м", fontsize=10.5, fontweight="bold", pad=6)
fig.subplots_adjust(left=0.02, right=0.88, top=0.90, bottom=0.06)
fig.savefig(OUT / "py_3d_view.png", dpi=220, facecolor=fig.get_facecolor())
plt.close(fig)

print("pngs:", *sorted(p.name for p in OUT.glob("*.png")))
