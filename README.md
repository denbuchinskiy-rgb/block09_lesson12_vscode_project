# Block 9 · Lesson 9.12 — Data Collection Pipeline (VS Code edition)

Учебный проект: **3 источника → RAW → CLEAN → LABELED → ML-READY → REPORTS**.
Данные полностью синтетические и генерируются внутри пайплайна; интернет и внешние файлы не нужны.

## Структура

- `main.py` — CLI-точка входа.
- `src/source_data.py` — генерация товаров, заказов, событий, HTML, имитация API, RAW + manifest.
- `src/validation.py` — проверки и разделение на CLEAN / REJECTED.
- `src/labels_ml.py` — расчёт `late_delivery`, признаки X, временное разбиение, baseline.
- `src/final_data_pipeline.py` — оркестрация, сохранение отчётов, Data Card и диаграммы.
- `tests/test_pipeline.py` — pytest-проверки количеств, меток, утечек и воспроизводимости.
- `notebooks/block09_lesson12_SOLVED_autonomous.ipynb` — runner-ноутбук для VS Code.
- `block09_lesson12_standalone_output/` — сюда складываются результаты.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Автор
Бучинский Даниил Константинович

