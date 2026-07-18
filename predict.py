"""День 6: пайплайн инференса для новых текстов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from scipy.sparse import csr_matrix, hstack

from src.io_utils import load_json_config, resolve_path
from src.paths import CONFIGS_DIR
from src.text_utils import ID_TO_LABEL, NUMERIC_FEATURES, preprocess_texts

DEMO_TEXTS = [
    "Good news for all investores in MOEX",
    "Unexpected cold snaps will lead to a decline in harvests and a drop in agricultural company shares",
    "Just a general information",
    "Apple stocks rose 5% after strong earnings report.",
    "Company announces massive layoffs amid restructuring.",
    "Market remains stable despite short-term volatility.",
    "EUR profit fell sharply compared to the same quarter last year.",
    "The firm signed a new long-term partnership deal.",
]


def load_artifacts(cfg: dict) -> dict:
    artifact = resolve_path(cfg.get("artifact_path", "models/best_bundle.joblib"))
    if artifact.exists():
        return joblib.load(artifact)

    return {
        "model": joblib.load(resolve_path(cfg["model_path"])),
        "vectorizer": joblib.load(resolve_path(cfg["vectorizer_path"])),
        "scaler": joblib.load(resolve_path(cfg["scaler_path"])),
        "numeric_features": joblib.load(resolve_path(cfg["features_path"])),
        "text_col": "text_lemm",
    }


def predict_sentiment(texts, artifacts: dict | None = None, config_path=None):
    """Предсказать тональность. Возвращает (метки, probs|None)."""
    if artifacts is None:
        cfg = load_json_config(config_path or (CONFIGS_DIR / "predict.json"))
        artifacts = load_artifacts(cfg)

    if isinstance(texts, str):
        texts = [texts]

    df = preprocess_texts(texts)
    text_col = artifacts.get("text_col", "text_lemm")
    numeric_features = artifacts.get("numeric_features", NUMERIC_FEATURES)

    X_tfidf = artifacts["vectorizer"].transform(df[text_col].astype(str))
    X_numeric = artifacts["scaler"].transform(df[numeric_features])
    X = hstack([X_tfidf, csr_matrix(X_numeric)])

    model = artifacts["model"]
    pred_ids = model.predict(X)
    labels = [ID_TO_LABEL[int(i)] for i in pred_ids]

    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    return labels, probs


def format_predictions(texts, labels, probs=None) -> str:
    lines = []
    for i, (text, label) in enumerate(zip(texts, labels)):
        line = f"[{i + 1}] {label}: {text}"
        if probs is not None:
            p = probs[i]
            parts = [
                f"{ID_TO_LABEL[j]}={p[j]:.3f}" for j in range(len(p))
            ]
            line += f"\n    вероятности: {', '.join(parts)}"
        lines.append(line)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Предсказание тональности новых текстов")
    parser.add_argument(
        "--config",
        default=str(CONFIGS_DIR / "predict.json"),
        help="Путь к конфигу инференса",
    )
    parser.add_argument("--text", action="append", default=None, help="Текст для классификации")
    parser.add_argument("--file", default=None, help="Файл: один текст на строку")
    parser.add_argument("--demo", action="store_true", help="Запуск на встроенных демо-примерах")
    parser.add_argument("--json", action="store_true", help="Вывести результат в JSON")
    args = parser.parse_args()

    if args.demo:
        texts = DEMO_TEXTS
    elif args.file:
        texts = [
            line.strip()
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif args.text:
        texts = args.text
    else:
        parser.error("Укажите --demo, --text или --file")

    labels, probs = predict_sentiment(texts, config_path=args.config)

    if args.json:
        payload = []
        for i, (text, label) in enumerate(zip(texts, labels)):
            item = {"text": text, "sentiment": label}
            if probs is not None:
                item["probabilities"] = {
                    ID_TO_LABEL[j]: float(probs[i][j]) for j in range(probs.shape[1])
                }
            payload.append(item)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_predictions(texts, labels, probs))
        print("\nВход: сырые тексты новостей")
        print("Выход: метка тональности (negative|neutral|positive) и вероятности классов")

if __name__ == "__main__":
    main()
