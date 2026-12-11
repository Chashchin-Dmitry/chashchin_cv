# Тема 7. Вертикальное отклонение от заданной наклонной плоскости как вычисляемое поле

Для каждой точки облака получить знаковое поле **dz = Z − (0.1·X + 1)** двумя независимыми способами: цепочкой арифметики скалярных полей в CloudCompare и векторной формулой в NumPy. Затем сравнить результаты по ID.

**Данные:** 300 точек XYZ + ID, метры, seed 42. ID 1–100 лежат на плоскости z = 0.1x + 1, ID 101–200 — на 0.05 м выше, ID 201–300 — на 0.05 м ниже. X и Y ∈ [0, 5]. ASCII, разделитель — пробел, 6 знаков после запятой.

## Файлы

| Файл | Что это |
|---|---|
| `data/source.txt` | исходник для обеих сред (`X Y Z ID`) |
| `src/generate.py` | генерация исходника |
| `cloudcompare/run_cc.sh` | цепочка CloudCompare командной строкой: X_coord → a_X → plane_z → dz |
| `cloudcompare/dz_bwr.xml` | шкала для Color Scales Manager: −0.05 синий, 0 белый, +0.05 красный |
| `src/compute_dz.py` | реализация на Python (NumPy + Plotly) |
| `src/compare.py` | проверка по ID → `results/comparison.md` |
| `src/figures.py` | рисунки для слайдов → `figures/*.svg, *.png` |
| `results/cc_dz.txt`, `cc_dz.bin`, `cc_dz_rgb.txt` | результат CloudCompare: все промежуточные поля, проект, dz в RGB |
| `results/python_dz.txt`, `dz_plotly.html` | результат Python и автономный интерактивный HTML |
| `CC07_Chashchin.pdf`, `slides.html`, `build.sh` | презентация и её сборка |

## Запуск

```bash
uv sync
uv run src/generate.py          # data/source.txt
./cloudcompare/run_cc.sh        # results/cc_dz*.txt (нужен CloudCompare в /Applications)
uv run src/compute_dz.py        # results/python_dz.txt, results/dz_plotly.html
uv run src/compare.py           # results/comparison.md
uv run src/figures.py           # figures/*.svg, *.png
./build.sh                      # CC07_Chashchin.pdf (нужен Google Chrome)
```

## Итоги проверки

| Проверка | Результат |
|---|---|
| Совпадение наборов ID | 300 из 300 |
| max \|dz_CC − ожидаемое\| | 1.0·10⁻⁶ м |
| max \|dz_Py − ожидаемое\| | 1.0·10⁻⁶ м |
| max \|dz_CC − dz_Py\| | 1.0·10⁻⁶ м (допуск 10⁻⁵) |
| RMSE (CC / Python / теория) | 0.040825 / 0.040825 / 0.05·√(2/3) = 0.040825 м |
| Среднее dz | ≈ 0 |
| Кратчайшее расстояние при dz = 0.05 | 0.049752 м = dz / √(1 + 0.1²) |

Расхождение 10⁻⁶ объясняется округлением исходника и результата до 6 знаков, а также тем, что CloudCompare хранит скалярные поля в float32. Подробно — в `results/comparison.md`.

## Версии

CloudCompare 2.13.2 · Python 3.12.12 · NumPy 2.5.4 · Plotly 7.1.0 · Matplotlib 3.11.2
