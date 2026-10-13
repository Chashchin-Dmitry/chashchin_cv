"""Симуляция наземного лазерного сканирования в горизонтальном сечении.

Сцена — цех 30 x 20 м с колоннами и оборудованием. Сканер стоит на станции
и посылает лучи с шагом по горизонтальному углу; каждый луч даёт точку на
ближайшей поверхности. Отсюда видно две вещи, ради которых TLS снимают
с нескольких станций: тени (затенённые зоны) и падение плотности с дальностью.

Запуск: uv run src/simulate.py  → figures/*.svg + числа покрытия в stdout.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

# Цвета: категориальные слоты 1–3 эталонной палитры (проверены all-pairs).
C = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.family": "PT Sans",
    "font.size": 11,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "svg.fonttype": "path",
})

# ---------- Сцена ----------
W, H = 30.0, 20.0
segments = [  # стены и прямоугольное оборудование, отрезки (x1, y1, x2, y2)
    (0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0),
]


def box(x, y, w, h):
    return [(x, y, x + w, y), (x + w, y, x + w, y + h),
            (x + w, y + h, x, y + h), (x, y + h, x, y)]


boxes = [(11, 7.5, 6, 4), (22, 13, 4, 3), (3.5, 14, 3, 2.5)]
for b in boxes:
    segments += box(*b)
columns = [(x, y, 0.35) for x in (7.5, 15, 22.5) for y in (5, 15)]  # (cx, cy, r)

SEG = np.array(segments, dtype=float)
CIR = np.array(columns, dtype=float)


def cast(origin, angles, max_range=60.0):
    """Расстояние до ближайшей поверхности по каждому лучу (inf — промах)."""
    ox, oy = origin
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    # отрезки: origin + t*d = p1 + u*(p2-p1)
    x1, y1, x2, y2 = SEG.T
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
        u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1), t, np.inf)
    best = t.min(axis=1)
    # колонны: |origin + t*d - c|^2 = r^2
    cx, cy, r = CIR.T
    fx, fy = ox - cx, oy - cy
    b = dx * fx + dy * fy
    c = fx**2 + fy**2 - r**2
    disc = b**2 - c
    with np.errstate(invalid="ignore"):
        tc = -b - np.sqrt(disc)
    tc = np.where((disc >= 0) & (tc > 1e-6), tc, np.inf)
    best = np.minimum(best, tc.min(axis=1))
    return np.where(best <= max_range, best, np.inf)


def scan(origin, step_deg, sigma=0.002, seed=0):
    rng = np.random.default_rng(seed)
    a = np.deg2rad(np.arange(0, 360, step_deg))
    rho = cast(origin, a)
    ok = np.isfinite(rho)
    rho = rho[ok] + rng.normal(0, sigma, ok.sum())
    a = a[ok]
    return np.c_[origin[0] + rho * np.cos(a), origin[1] + rho * np.sin(a)]


# ---------- Покрытие поверхностей ----------
def surface_samples(step=0.05):
    pts, nrm = [], []
    for x1, y1, x2, y2 in SEG:
        L = np.hypot(x2 - x1, y2 - y1)
        n = max(int(L / step), 1)
        s = (np.arange(n) + 0.5) / n
        pts.append(np.c_[x1 + s * (x2 - x1), y1 + s * (y2 - y1)])
        nv = np.array([-(y2 - y1), x2 - x1]) / L
        nrm.append(np.repeat(nv[None], n, 0))
    for cx, cy, r in CIR:
        n = int(2 * np.pi * r / step)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts.append(np.c_[cx + r * np.cos(th), cy + r * np.sin(th)])
        nrm.append(np.c_[np.cos(th), np.sin(th)])
    return np.vstack(pts), np.vstack(nrm)


SURF, NORM = surface_samples()


def visible(origin, max_inc_deg=75.0):
    v = SURF - np.asarray(origin)
    d = np.hypot(*v.T)
    a = np.arctan2(v[:, 1], v[:, 0])
    hit = cast(origin, a)
    seen = np.abs(hit - d) < 0.03
    cosi = np.abs((v / d[:, None] * NORM).sum(1))
    return seen & (cosi > np.cos(np.deg2rad(max_inc_deg)))


stations = [(5.0, 9.0), (19.5, 4.0), (19.0, 17.0)]
vis = [visible(s) for s in stations]
cov1 = vis[0].mean() * 100
cov3 = np.logical_or.reduce(vis).mean() * 100
cov2 = np.logical_or(vis[0], vis[1]).mean() * 100
print(f"покрытие: 1 станция {cov1:.0f}%, 2 станции {cov2:.0f}%, 3 станции {cov3:.0f}%")


# ---------- Рисунок 1: одна станция против трёх ----------
def draw_scene(ax):
    for x, y, w, h in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="#f1f0ec", ec="none", zorder=0))
    for cx, cy, r in CIR:
        ax.add_patch(plt.Circle((cx, cy), r, fc="#f1f0ec", ec="none", zorder=0))
    ax.set_xlim(-0.8, W + 0.8)
    ax.set_ylim(-0.8, H + 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def station_marker(ax, s, color, label):
    ax.plot(*s, marker="o", ms=14, mfc=color, mec="white", mew=2, zorder=5)
    ax.annotate(label, s, xytext=(0, -22), textcoords="offset points",
                ha="center", fontsize=14, color=INK, fontweight="bold")


def shadow_rays(ax, s, color, alpha=0.12):
    a = np.deg2rad(np.arange(0, 360, 1.0))
    rho = cast(s, a)
    for ai, r in zip(a, rho):
        ax.plot([s[0], s[0] + r * np.cos(ai)], [s[1], s[1] + r * np.sin(ai)],
                color=color, lw=0.4, alpha=alpha, zorder=1)


fig, axes = plt.subplots(1, 2, figsize=(13, 5.1))
ax = axes[0]
draw_scene(ax)
shadow_rays(ax, stations[0], C[0])
p = scan(stations[0], 0.2)
ax.scatter(*p.T, s=5, c=C[0], lw=0, zorder=3)
miss = SURF[~vis[0]]
ax.scatter(*miss.T, s=5, c="#b5b4ad", lw=0, zorder=2)
station_marker(ax, stations[0], C[0], "S1")
ax.set_title(f"1 станция — снято {cov1:.0f}% поверхностей", loc="left",
             fontsize=17, color=INK, pad=10)

ax = axes[1]
draw_scene(ax)
for i, s in enumerate(stations):
    shadow_rays(ax, s, C[i], alpha=0.06)
    p = scan(s, 0.2, seed=i)
    ax.scatter(*p.T, s=5, c=C[i], lw=0, zorder=3 + (2 - i) * 0.1)
miss = SURF[~np.logical_or.reduce(vis)]
ax.scatter(*miss.T, s=5, c="#b5b4ad", lw=0, zorder=2)
for i, s in enumerate(stations):
    station_marker(ax, s, C[i], f"S{i + 1}")
ax.set_title(f"3 станции — снято {cov3:.0f}%", loc="left",
             fontsize=17, color=INK, pad=10)
fig.tight_layout(w_pad=2)
fig.savefig(OUT / "stations.svg", transparent=True)
plt.close(fig)


# ---------- Рисунок 2: шаг между точками от дальности ----------
rng_m = np.linspace(0, 100, 201)
modes = [  # шаг по углу и подпись (порядок как у типового фазового сканера)
    (0.009, "высокое: 1,6 мм на 10 м"),
    (0.018, "среднее: 3,1 мм на 10 м"),
    (0.036, "обзорное: 6,3 мм на 10 м"),
]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for (da, lab), col in zip(modes, C):
    s = rng_m * np.deg2rad(da) * 1000
    ax.plot(rng_m, s, color=col, lw=2)
    ax.annotate(lab.split(":")[0], (100, s[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK2, fontsize=11)
ax.set_xlim(0, 100)
ax.set_ylim(0, 70)
ax.set_xlabel("дальность до поверхности, м")
ax.set_ylabel("шаг между соседними точками, мм")
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.axvline(10, color=MUTED, lw=1, ls=(0, (3, 3)))
fig.tight_layout()
fig.savefig(OUT / "spacing.svg", transparent=True)
plt.close(fig)

print("готово:", *sorted(p.name for p in OUT.glob("*.svg")))
