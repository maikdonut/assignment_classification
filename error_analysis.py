"""День 5: анализ ошибок и матрица ошибок для лучшей модели."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.io_utils import load_json_config, resolve_path
from src.metrics import analyze_errors
from src.paths import CLEAN_DATA_PATH, CONFIGS_DIR, RESULTS_DIR
from src.text_utils import ID_TO_LABEL, NUMERIC_FEATURES, encode_labels


def load_best_bundle(cfg: dict):
    artifact = resolve_path(cfg.get("artifact_path", "models/best_bundle.joblib"))
    if artifact.exists():
        return joblib.load(artifact)

    model = joblib.load(resolve_path(cfg["model_path"]))
    vectorizer = joblib.load(resolve_path(cfg["vectorizer_path"]))
    scaler = joblib.load(resolve_path(cfg["scaler_path"]))
    features = joblib.load(resolve_path(cfg["features_path"]))
    return {
        "model": model,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "numeric_features": features,
        "text_col": "text_lemm",
        "random_state": 42,
        "test_size": 0.2,
    }


def run_error_analysis(
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
) -> None:
    cfg_path = config_path or (CONFIGS_DIR / "predict.json")
    cfg = load_json_config(cfg_path)
    # Prefer train_improved paths if present
    improved_cfg_path = CONFIGS_DIR / "train_improved.json"
    if improved_cfg_path.exists():
        improved_cfg = load_json_config(improved_cfg_path)
        cfg = {**cfg, **improved_cfg}

    bundle = load_best_bundle(cfg)
    data_path = resolve_path(data_path) if data_path else CLEAN_DATA_PATH
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if "label" in df.columns:
        y = df["label"].values
    else:
        y = encode_labels(df["sentiment"]).values

    text_col = bundle.get("text_col", "text_lemm")
    if text_col not in df.columns:
        text_col = "text_clean" if "text_clean" in df.columns else "text"

    numeric_features = bundle.get("numeric_features", NUMERIC_FEATURES)
    random_state = bundle.get("random_state", 42)
    test_size = bundle.get("test_size", 0.2)

    idx = pd.RangeIndex(len(df))
    _, idx_test, _, y_test = train_test_split(
        idx, y, test_size=test_size, random_state=random_state, stratify=y
    )

    vectorizer = bundle["vectorizer"]
    scaler = bundle["scaler"]
    model = bundle["model"]

    X_tfidf = vectorizer.transform(df.loc[idx_test, text_col].astype(str))
    X_numeric = scaler.transform(df.loc[idx_test, numeric_features])
    X_test = hstack([X_tfidf, csr_matrix(X_numeric)])
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    labels = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Матрица ошибок")
    plt.ylabel("Истина")
    plt.xlabel("Предсказание")
    plt.tight_layout()
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Сохранено: {cm_path}")

    texts = df.loc[idx_test, "text"].astype(str).values
    analyze_errors(
        y_test,
        y_pred,
        texts,
        n_examples=10,
        output_path=str(RESULTS_DIR / "error_analysis.txt"),
        label_names=ID_TO_LABEL,
    )


def main():
    parser = argparse.ArgumentParser(description="Анализ ошибок лучшей модели")
    parser.add_argument(
        "--config",
        default=str(CONFIGS_DIR / "train_improved.json"),
        help="Конфиг с путями к артефактам модели",
    )
    parser.add_argument(
        "--input",
        default=str(CLEAN_DATA_PATH),
        help="Обработанный CSV для того же train/test split",
    )
    args = parser.parse_args()
    run_error_analysis(config_path=args.config, data_path=args.input)


if __name__ == "__main__":
    main()
