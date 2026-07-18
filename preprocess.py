"""День 2: очистка текста, кодирование меток, признаки, сохранение CSV."""
from __future__ import annotations

import argparse

from src.io_utils import load_raw_dataframe, resolve_path
from src.paths import CLEAN_DATA_PATH, PROCESSED_DIR, RAW_DATA_PATH
from src.text_utils import preprocess_dataframe


def run_preprocess(input_path=None, output_path=None, with_lemmas: bool = True) -> None:
    output_path = resolve_path(output_path) if output_path else CLEAN_DATA_PATH
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataframe(input_path)
    print(f"Загружено {len(df)} строк из {input_path or RAW_DATA_PATH}")

    df = preprocess_dataframe(df, with_lemmas=with_lemmas)
    df.to_csv(output_path, index=False)

    print(f"Сохранён обработанный датасет: {output_path} ({len(df)} строк)")
    print(f"Колонки: {list(df.columns)}")
    print("\nРаспределение меток:")
    print(df["label"].value_counts().sort_index())

    samples = df[["text", "text_clean"]].head(3)
    if with_lemmas and "text_lemm" in df.columns:
        samples = df[["text", "text_clean", "text_lemm"]].head(3)
    print("\nПримеры предобработки:")
    print(samples.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Предобработка текстов финансовых новостей")
    parser.add_argument("--input", default=str(RAW_DATA_PATH), help="Путь к сырому CSV")
    parser.add_argument("--output", default=str(CLEAN_DATA_PATH), help="Путь к выходному CSV")
    parser.add_argument(
        "--no-lemmas",
        action="store_true",
        help="Пропустить лемматизацию spaCy (быстрее, для smoke-тестов)",
    )
    args = parser.parse_args()
    run_preprocess(
        input_path=args.input,
        output_path=args.output,
        with_lemmas=not args.no_lemmas,
    )


if __name__ == "__main__":
    main()
