"""День 3: обучение baseline TF-IDF + логистическая регрессия."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.io_utils import load_json_config, resolve_path
from src.paths import CONFIGS_DIR, MODELS_DIR, RESULTS_DIR
from src.text_utils import ID_TO_LABEL, encode_labels


def train_baseline(config_path: str | Path) -> float:
    cfg = load_json_config(config_path)
    input_path = resolve_path(cfg["input_path"])
    model_path = resolve_path(cfg["model_path"])
    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    text_col = "text_clean" if "text_clean" in df.columns else cfg.get("text_col", "text")
    if "label" in df.columns:
        y = df["label"].values
    else:
        y = encode_labels(df[cfg.get("target_col", "sentiment")]).values

    X = df[text_col].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.get("test_size", 0.2),
        random_state=cfg.get("random_state", 42),
        stratify=y,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=5000, ngram_range=(1, 2)),
            ),
            (
                "clf",
                LogisticRegression(max_iter=200, n_jobs=-1),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    target_names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
    report = classification_report(y_test, y_pred, target_names=target_names)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(report)
    print(f"Macro F1: {f1:.4f}")

    baseline_path = results_dir / "baseline_result.txt"
    baseline_path.write_text(f"Базовый Macro F1: {f1:.4f}\n", encoding="utf-8")
    print(f"Сохранено: {baseline_path}")

    joblib.dump(
        {
            "pipeline": pipeline,
            "text_col": text_col,
            "label_map": ID_TO_LABEL,
            "config": cfg,
        },
        model_path,
    )
    print(f"Модель сохранена: {model_path}")
    return f1


def main():
    parser = argparse.ArgumentParser(description="Обучение baseline-классификатора")
    parser.add_argument(
        "--config",
        default=str(CONFIGS_DIR / "train_baseline.json"),
        help="Путь к JSON-конфигу",
    )
    args = parser.parse_args()
    train_baseline(args.config)


if __name__ == "__main__":
    main()
