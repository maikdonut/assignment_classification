# Классификация тональности финансовых новостей

Учебный mini-product: классификация новостей на классы **negative / neutral / positive**.

## Датасет

- Файл: `data/data.csv` (заголовки в стиле Financial PhraseBank)
- Колонки: `Sentence`, `Sentiment` (в пайплайне переименовываются в `text`, `sentiment`)
- Размер: ~5842 примеров

## Установка

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Все команды запускайте из корня проекта.

## Пайплайн

```bash
# 1. EDA
python load_data.py

# 2. Предобработка (очистка + лемматизация + признаки)
python preprocess.py

# 3. Baseline: TF-IDF + логистическая регрессия
python train_baseline.py

# 4. Улучшения + сохранение лучшей модели
python train_improved.py

# 5. Анализ ошибок
python error_analysis.py

# 6. Инференс
python predict.py --demo
python predict.py --text "Apple stocks rose 5% after earnings."
python predict.py --file path/to/texts.txt
```

## Результаты (Macro F1)

| Метод | Macro F1 | Улучшение |
|-------|----------|-----------|
| Baseline TF-IDF + LogReg | 0.5634 | - |
| + лемматизация | 0.6557 | +16.4% |
| **Инференс: лемматизированный TF-IDF + числовые признаки** | **0.6601** | **+17.2%** |
| TF-IDF триграммы | 0.6300 | +11.8% |
| Random Forest | 0.5111 | хуже |

Точные числа — в `results/results.txt` после `train_improved.py`.  
Для инференса используется пайплайн **features** (та же архитектура, что лучшая модель в ноутбуке).

Vectorizer и scaler обучаются только на train (без утечки данных из теста).

## Артефакты

| Путь | Описание |
|------|----------|
| `data/processed/clean_news.csv` | Обработанный датасет |
| `models/baseline_logreg.joblib` | Baseline sklearn Pipeline |
| `models/best_bundle.joblib` | Лучшая модель + vectorizer + scaler |
| `results/baseline_result.txt` | Macro F1 baseline |
| `results/results.txt` | Таблица сравнения методов |
| `results/confusion_matrix.png` | Матрица ошибок |
| `results/error_analysis.txt` | Разбор ошибок |

Файлы моделей (`*.joblib`) в `.gitignore` — их нужно пересобрать скриптами обучения.

## Вход и выход инференса

- **Вход:** сырые тексты новостей (английский)
- **Обработка:** как при обучении (`clean_text` → лемматизация → числовые признаки → TF-IDF + масштабирование)
- **Выход:** метка класса и вероятности negative / neutral / positive

## Ограничения модели

- Обучена на коротких финансовых заголовках; длинные статьи могут потребовать обрезки/разбиения.
- Доменный жаргон и тикеры часто путают классы (особенно neutral ↔ negative).
- Классический TF-IDF без широкого контекста за пределами n-грамм.
- Дисбаланс классов влияет на редкие метки; `class_weight='balanced'` смягчает, но не убирает смещение.
- Для лемматизации на train и inference нужен spaCy-модель `en_core_web_sm`.

## Структура проекта

```
load_data.py / preprocess.py / train_baseline.py / train_improved.py
error_analysis.py / predict.py
src/          # общие утилиты текста, метрик, путей
configs/      # JSON-конфиги
data/         # сырые и обработанные данные
models/       # обученные артефакты
results/      # метрики и графики
notebooks/    # исследовательские эксперименты
```
