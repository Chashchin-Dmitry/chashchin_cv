# chashchin_cv

Репозиторий для сдачи работ по дисциплине **«Модели и методы обработки пространственной информации»** (ММОПИ), МФТИ, ФРКТ, магистратура, 2026/2027.

Студент: **Чащин Дмитрий Владимирович**, группа **М01-604** (Вариант 7).

---

## Работы по курсу (1 / 2 / 3)

| № | Работа | Папка | Тема | Ключевые материалы | Итог |
|---|---|---|---|---|---|
| **1** | **Работа 1 (Вариант 7)** | [`referat-07-tls/`](referat-07-tls/) | Реферат: наземные лазерные сканеры (TLS) | [Презентация PDF](referat-07-tls/TLS_Chashchin.pdf), [симуляция станций](referat-07-tls/src/simulate.py) | 1 станция: 49% → 3 станции: 84% покрытия |
| **2** | **Работа 2 (Вариант 7)** | [`cc-07-vertical-deviation/`](cc-07-vertical-deviation/) | Вертикальное отклонение от наклонной плоскости: CloudCompare и Python | [Презентация PDF](cc-07-vertical-deviation/CC07_Chashchin.pdf), [сравнение по ID](cc-07-vertical-deviation/results/comparison.md), [данные](cc-07-vertical-deviation/data/source.txt) | 300/300 ID совпали до `1·10⁻⁶ м`, RMSE `0.040825 м` |
| **3** | **Работа 3 (Вариант 7)** | [`pc-07-dgcnn-rotation/`](pc-07-dgcnn-rotation/) | Классификация 3D-объектов: повороты в DGCNN (ScanObjectNN `OBJ_ONLY`) | [Отчёт `REPORT.md`](pc-07-dgcnn-rotation/REPORT.md), [Презентация PDF](pc-07-dgcnn-rotation/PC07_Chashchin.pdf), [чекпоинты](pc-07-dgcnn-rotation/checkpoints/), [датасет `.h5`](pc-07-dgcnn-rotation/data/h5_files/main_split_nobg/) | `no_rot_aug` 90°: −35.3 п.п.; `with_rot_aug`: разброс 1.03 п.п., OA@0° 0.845 |

---

## Структура

Каждое задание находится в отдельной папке со своим `README.md` и воспроизводимым окружением:

```text
chashchin_cv/
├── README.md
├── referat-07-tls/             ← Работа 1: реферат по TLS + симуляция станций
├── cc-07-vertical-deviation/   ← Работа 2: CloudCompare + Python, сравнение по ID
└── pc-07-dgcnn-rotation/       ← Работа 3: DGCNN на ScanObjectNN, данные, веса, отчёт
```

## Оформление и запуск (`uv`)

- Вся документация и отчёты оформлены в Markdown.
- Проекты используют менеджер зависимостей [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Запуск любого задания:

  ```bash
  cd <папка задания>
  uv sync
  uv run <команда из README задания>
  ```
