# ML Homework 2026 — HW1 (PRO)

Прогноз цены подержанного автомобиля: EDA, линейные модели, Feature Engineering, бизнес-метрики и Streamlit.

## Сдача

Сдаётся трек **PRO**, материалы в папке:

```text
src/PRO/HW1/
├── notebooks/AI_HW1_Regression_with_inference_pro.ipynb
├── model.pickle
├── CONCLUSIONS.md
├── app.py
├── requirements.txt
└── run_app.bat
```

## Streamlit

- Локально (из `src/PRO/HW1`):

```bash
streamlit run app.py
```

или `run_app.bat` (Windows, через `.venv` проекта),
или `{path_to_repo}\ml_homework_2026\.venv\Scripts\python.exe -m streamlit run app.py`

- Streamlit Community Cloud: https://mlhomework2026-dxq4l8hljmhvdgexpjxtnt.streamlit.app/  
  (entrypoint `src/PRO/HW1/app.py`, зависимости из `src/PRO/HW1/requirements.txt`).

## Зависимости приложения

См. `src/PRO/HW1/requirements.txt`. Полный стек ноутбука (profiling и т.п.) — в корневом `pyproject.toml`.

## Кратко по решению

1. EDA и предобработка (в т.ч. разбор `torque`, марка из `name`).
2. Модели на вещественных признаках: Linear / Lasso / ElasticNet / Ridge.
3. OHE категорий + Ridge; затем **Feature Engineering** и log-таргет.
4. Бизнес-метрики (±10% и кастомная с штрафом за недопрогноз).
5. Инференс: Pipeline FE + `StandardScaler` + `OneHotEncoder` + Ridge (log-target) в `model.pickle`.
6. Выводы и UX-оценка приложения — в `CONCLUSIONS.md`.
