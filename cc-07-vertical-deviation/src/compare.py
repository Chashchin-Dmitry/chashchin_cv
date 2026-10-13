"""Проверка: CloudCompare против Python против ожидаемых значений, по ID.

Отдельный шаг после обеих реализаций. Пишет results/comparison.md.

Запуск: uv run src/compare.py
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TOL = 1e-5                                    # допуск задания, м


def load(path):
    with open(path) as f:
        names = f.readline().lstrip("/").split()
    data = np.loadtxt(path, comments="//")
    return {n: data[:, i] for i, n in enumerate(names)}


src = load(ROOT / "data" / "source.txt")
cc = load(RES / "cc_dz.txt")
py = load(RES / "python_dz.txt")
rgb = load(RES / "cc_dz_rgb.txt")


def by_id(d, key):
    order = np.argsort(d["ID"])
    return d["ID"][order].astype(int), d[key][order]


ids, x0 = by_id(src, "X")
ids_cc, dz_cc = by_id(cc, "dz")
ids_py, dz_py = by_id(py, "dz")
assert np.array_equal(ids, ids_cc) and np.array_equal(ids, ids_py), "наборы ID различаются"

expected = np.select([ids <= 100, ids <= 200], [0.0, 0.05], -0.05)

# сохранность XYZ в экспорте CloudCompare
xyz_err = max(np.abs(by_id(cc, k)[1] - by_id(src, k)[1]).max() for k in "XYZ")

err_cc = np.abs(dz_cc - expected).max()
err_py = np.abs(dz_py - expected).max()
err_cc_py = np.abs(dz_cc - dz_py).max()
rmse_true = np.sqrt(2 / 3 * 0.05**2)

stats = {
    "CloudCompare": (dz_cc.mean(), np.sqrt(np.mean(dz_cc**2))),
    "Python": (dz_py.mean(), np.sqrt(np.mean(dz_py**2))),
}

# контрольные точки: первые две из каждой группы
ctrl = [1, 2, 101, 102, 201, 202]
rows = []
for i in ctrl:
    k = i - 1
    rows.append(f"| {i} | {expected[k]:+.6f} | {dz_cc[k]:+.6f} | {dz_py[k]:+.6f} | "
                f"{dz_cc[k] - dz_py[k]:+.1e} |")

# цвет: шкала CloudCompare на трёх уровнях
rid, r = by_id(rgb, "R")
_, g = by_id(rgb, "G")
_, b = by_id(rgb, "B")
col = {lvl: tuple(int(v) for v in (r[expected == lvl][0], g[expected == lvl][0], b[expected == lvl][0]))
       for lvl in (-0.05, 0.0, 0.05)}

ok = max(err_cc, err_py, err_cc_py, xyz_err) <= TOL
lines = [
    "# Сравнение результатов",
    "",
    f"Точек: {ids.size}, наборы ID совпадают. Допуск задания: {TOL:g} м.",
    "",
    "## Контрольные точки",
    "",
    "| ID | ожидаемое dz, м | CloudCompare, м | Python, м | разность CC − Py |",
    "|---|---|---|---|---|",
    *rows,
    "",
    "## Всё поле",
    "",
    "| Проверка | Значение |",
    "|---|---|",
    f"| max \\|dz_CC − ожидаемое\\| | {err_cc:.1e} м |",
    f"| max \\|dz_Py − ожидаемое\\| | {err_py:.1e} м |",
    f"| max \\|dz_CC − dz_Py\\| | {err_cc_py:.1e} м |",
    f"| max отклонение XYZ после экспорта CC | {xyz_err:.1e} м |",
    *(f"| {n}: среднее / RMSE | {m:+.1e} / {s:.6f} м |" for n, (m, s) in stats.items()),
    f"| RMSE ожидаемое √(2/3·0.05²) | {rmse_true:.6f} м |",
    "",
    "## Цвет шкалы CloudCompare (dz → RGB)",
    "",
    "| dz, м | RGB |",
    "|---|---|",
    *(f"| {lvl:+.2f} | {c} |" for lvl, c in col.items()),
    "",
    f"**Итог: {'все проверки в допуске' if ok else 'ЕСТЬ ПРЕВЫШЕНИЕ ДОПУСКА'}.**",
]
(RES / "comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
