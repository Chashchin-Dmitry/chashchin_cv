"""Синтетический исходный набор для обеих реализаций.

300 точек в метрах: по 100 на плоскости z = 0.1x + 1, на 0.05 м выше и на 0.05 м ниже.
X и Y равномерно в [0, 5], seed 42. Столбцы: X Y Z ID, разделитель — пробел,
XYZ с шестью знаками, ID целый.

Запуск: uv run src/generate.py  → data/source.txt
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
A, B = 0.1, 1.0                      # плоскость z = A·x + B
OFFSETS = (0.0, +0.05, -0.05)        # группы: на плоскости, выше, ниже
N_PER_GROUP = 100
SEED = 42

rng = np.random.default_rng(SEED)
n = N_PER_GROUP * len(OFFSETS)
xy = np.round(rng.uniform(0.0, 5.0, size=(n, 2)), 6)
offset = np.repeat(OFFSETS, N_PER_GROUP)
z = np.round(A * xy[:, 0] + B + offset, 6)
ids = np.arange(1, n + 1)

out = ROOT / "data" / "source.txt"
out.parent.mkdir(exist_ok=True)
np.savetxt(out, np.c_[xy, z, ids], fmt=["%.6f", "%.6f", "%.6f", "%d"],
           header="X Y Z ID", comments="//")
print(f"{out.relative_to(ROOT)}: {n} точек, ID 1–{n}; "
      f"группы ID 1–100 (dz=0), 101–200 (+0.05), 201–300 (−0.05)")
