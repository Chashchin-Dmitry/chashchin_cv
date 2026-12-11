# Практическая работа · Вариант 7 · Повороты объектов в DGCNN (ScanObjectNN)

Исследование влияния угловых поворотов тестовых 3D-объектов (0°, 30°, 60°, 90°, 180°) вокруг вертикальной оси **Y** и аугментации поворотами при обучении на качество классификации облаков точек архитектурой **DGCNN** (`k = 20`, 1024 точки) на реальном датасете **ScanObjectNN (`OBJ_ONLY`, 15 классов)**.

Подробный отчёт с описанием датасета, архитектурой, графиками, матрицами ошибок и выводами: [`REPORT.md`](REPORT.md).

## Структура папки

| Файл / каталог | Что это |
|---|---|
| `REPORT.md` | полный отчёт по практической работе (критерии 1–8) |
| `PARAMETER_CHOICES.md` | обоснование гиперпараметров и канонизации азимута `canonicalize_yaw` |
| `PC07_Chashchin.pdf` | итоговая презентация (12 слайдов, сгенерирована из `slides.html`) |
| `slides.html`, `build.sh` | исходник презентации и скрипт сборки PDF через headless Chrome |
| `data/h5_files/main_split_nobg/` | датасет ScanObjectNN `OBJ_ONLY` (`training_objectdataset.h5` 46.5 МБ и `test_objectdataset.h5` 11.4 МБ, уже в репозитории) |
| `src/` | модульный PyTorch-пайплайн (`download_data`, `inspect_data`, `dataset`, `model`, `train`, `evaluate`, `run_all`, `plot_results`, `visualize_open3d`, `validate_results`) |
| `checkpoints/` | 6 обученных чекпоинтов `.pt` (`no_rot_aug` и `with_rot_aug` × сиды `42, 123, 2026`) |
| `results/` | `environment.json`, `dataset_stats.json`, `summary.json`, `summary_tables.md`, `test_points_1024.npz`, `predictions_*_seed42/`, логи `run_*.json` |
| `figures/` | 8 итоговых графиков PNG (300 DPI) |

## Воспроизведение и запуск

```bash
uv sync
# uv run python -m src.download_data   # опционально: OBJ_ONLY (.h5) уже включён в репозиторий
uv run python -m src.inspect_data      # проверка статистики и вертикальной оси Y
uv run python -m src.run_all --resume  # обучение 2 режимов × 3 сида + оценка на 5 углах
uv run python -m src.plot_results      # построение графиков в figures/
uv run python -m src.validate_results  # автопроверка артефактов и метрик
./build.sh                             # сборка PC07_Chashchin.pdf из slides.html
```

Для 3D-просмотра через Open3D (при установленном extra `uv sync --extra viz3d`):
```bash
uv run python -m src.visualize_open3d
```

## Краткие итоги (mean ± std по 3 сидам: 42, 123, 2026)

| Режим обучения | Угол | Overall Accuracy | Mean Class Accuracy | Macro F1-score | Падение OA от 0° |
|---|---:|---:|---:|---:|---:|
| `no_rot_aug` | 0° | 0.8101 ± 0.0128 | 0.7833 ± 0.0208 | 0.7807 ± 0.0182 | 0.0000 |
| `no_rot_aug` | 30° | 0.7487 ± 0.0101 | 0.7142 ± 0.0123 | 0.7173 ± 0.0097 | -0.0614 |
| `no_rot_aug` | 60° | 0.5032 ± 0.0072 | 0.4565 ± 0.0166 | 0.4066 ± 0.0066 | -0.3069 |
| `no_rot_aug` | 90° | **0.4573 ± 0.0099** | **0.4133 ± 0.0128** | **0.3657 ± 0.0105** | **-0.3528** |
| `no_rot_aug` | 180° | 0.7980 ± 0.0045 | 0.7602 ± 0.0109 | 0.7639 ± 0.0070 | -0.0120 |
| `with_rot_aug` | 0° | **0.8451 ± 0.0078** | **0.8263 ± 0.0111** | **0.8339 ± 0.0102** | 0.0000 |
| `with_rot_aug` | 30° | 0.8348 ± 0.0056 | 0.8104 ± 0.0126 | 0.8178 ± 0.0099 | -0.0103 |
| `with_rot_aug` | 60° | 0.8365 ± 0.0024 | 0.8157 ± 0.0081 | 0.8217 ± 0.0048 | -0.0086 |
| `with_rot_aug` | 90° | 0.8417 ± 0.0061 | 0.8256 ± 0.0129 | 0.8281 ± 0.0106 | -0.0034 |
| `with_rot_aug` | 180° | 0.8422 ± 0.0035 | 0.8204 ± 0.0081 | 0.8267 ± 0.0063 | -0.0029 |

**Платформа:** Windows 11, NVIDIA GeForce RTX 5080 (16 303 MiB, CUDA 12.8, `torch 2.11.0+cu128`), Python 3.12.16.
