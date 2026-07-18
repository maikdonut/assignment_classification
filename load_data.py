"""День 1: загрузка датасета и базовый EDA."""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import seaborn as sns

from src.io_utils import load_raw_dataframe, resolve_path
from src.paths import RAW_DATA_PATH, RESULTS_DIR


def run_eda(csv_path=None, results_dir=None) -> None:
    results_dir = resolve_path(results_dir) if results_dir else RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataframe(csv_path)
    print(f"Размерность: {df.shape}")
    print("\nПервые строки:")
    print(df.head())
    print("\nИнформация о данных:")
    print(df.info())
    print("\nПропуски:")
    print(df.isnull().sum())

    df = df.dropna(subset=["text"]).copy()
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    print("\nРаспределение классов:")
    print(df["sentiment"].value_counts())
    print("\nСтатистика длин текстов:")
    print(df["text_length"].describe())

    print("\nПримеры по классам:")
    for sentiment in df["sentiment"].unique():
        sample = df[df["sentiment"] == sentiment]["text"].iloc[0]
        print(f"\n=== {sentiment} ===")
        print(sample)

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="sentiment", order=["negative", "neutral", "positive"])
    plt.title("Распределение классов")
    plt.tight_layout()
    dist_path = results_dir / "sentiment_distribution.png"
    plt.savefig(dist_path)
    plt.close()
    print(f"\nСохранено: {dist_path}")

    plt.figure(figsize=(8, 5))
    df["text_length"].hist(bins=50)
    plt.xlabel("Длина текста")
    plt.ylabel("Количество")
    plt.title("Распределение длин текстов")
    plt.tight_layout()
    len_path = results_dir / "text_length_distribution.png"
    plt.savefig(len_path)
    plt.close()
    print(f"Сохранено: {len_path}")

    notes = [
        "Наблюдения по EDA:",
        f"- Размер датасета: {df.shape[0]} строк, {df.shape[1]} колонок после удаления пропусков.",
        f"- Классы: {', '.join(df['sentiment'].astype(str).unique())}.",
        "- Дисбаланс классов ожидаем (neutral часто доминирует в финансовых новостях).",
        f"- Средняя длина текста: {df['text_length'].mean():.1f} символов; "
        f"среднее число слов: {df['word_count'].mean():.1f}.",
        "- Короткие заголовки/сниппеты; хорошо подходят TF-IDF и линейные модели.",
    ]
    notes_path = results_dir / "eda_notes.txt"
    notes_path.write_text("\n".join(notes), encoding="utf-8")
    print(f"Сохранено: {notes_path}")
    print("\n".join(notes))


def main():
    parser = argparse.ArgumentParser(description="Загрузка данных и EDA")
    parser.add_argument("--input", default=str(RAW_DATA_PATH), help="Путь к сырому CSV")
    parser.add_argument("--results-dir", default=None, help="Папка для графиков и заметок")
    args = parser.parse_args()
    run_eda(csv_path=args.input, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
