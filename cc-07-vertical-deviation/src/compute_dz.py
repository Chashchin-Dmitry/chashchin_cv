"""Python-реализация: вертикальное отклонение от плоскости z = 0.1x + 1.

Читает только исходник data/source.txt, результат CloudCompare не использует.
Пишет results/python_dz.txt и автономный results/dz_plotly.html
(Plotly.js встроен, открывается без интернета).

Запуск: uv run src/compute_dz.py
"""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
A, B = 0.1, 1.0
LIM = 0.05                                    # фиксированные пределы шкалы, м
SCALE = [[0.0, "rgb(0,0,255)"], [0.5, "rgb(255,255,255)"], [1.0, "rgb(255,0,0)"]]

# --- вычисление ---
x, y, z, ids = np.loadtxt(ROOT / "data" / "source.txt", comments="//", unpack=True)
ids = ids.astype(int)

dz = z - (A * x + B)                          # вертикальное отклонение, м
d_perp = dz / np.sqrt(1 + A**2)               # кратчайшее расстояние до плоскости, м
mean = dz.mean()
rmse = np.sqrt(np.mean(dz**2))

print(f"точек: {dz.size}")
print(f"dz: min {dz.min():+.6f}  max {dz.max():+.6f}  mean {mean:+.2e}  RMSE {rmse:.6f} м")
print(f"кратчайшее расстояние при dz = 0.05: {0.05 / np.sqrt(1 + A**2):.6f} м")

out = ROOT / "results"
out.mkdir(exist_ok=True)
np.savetxt(out / "python_dz.txt", np.c_[ids, x, y, z, dz],
           fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"],
           header="ID X Y Z dz", comments="//")

# --- отображение ---
xx, yy = np.meshgrid([0, 5], [0, 5])
fig = go.Figure([
    go.Surface(x=xx, y=yy, z=A * xx + B, showscale=False, opacity=0.25,
               colorscale=[[0, "#9a9a9a"], [1, "#9a9a9a"]], name="плоскость",
               hoverinfo="skip"),
    go.Scatter3d(
        x=x, y=y, z=z, mode="markers",
        marker=dict(size=4, color=dz, colorscale=SCALE, cmin=-LIM, cmax=LIM,
                    line=dict(width=0.5, color="#555"),
                    colorbar=dict(title="dz, м", tickvals=[-LIM, 0, LIM])),
        customdata=np.c_[ids, dz],
        hovertemplate="ID %{customdata[0]}<br>dz = %{customdata[1]:+.6f} м<extra></extra>",
    ),
])
fig.update_layout(
    title=f"Вертикальное отклонение dz от z = 0.1x + 1 · {dz.size} точек · "
          f"RMSE {rmse:.6f} м",
    scene=dict(xaxis_title="X, м", yaxis_title="Y, м", zaxis_title="Z, м",
               aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.5)),
    margin=dict(l=0, r=0, t=50, b=0),
)
fig.write_html(out / "dz_plotly.html", include_plotlyjs=True)
print("results/python_dz.txt, results/dz_plotly.html")
