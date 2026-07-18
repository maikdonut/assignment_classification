"""День 4: обучение улучшенных моделей и выбор лучшей."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.io_utils import load_json_config, resolve_path
from src.metrics import compare_methods
from src.paths import CONFIGS_DIR, MODELS_DIR, RESULTS_DIR
from src.text_utils import NUMERIC_FEATURES, encode_labels


def _split_indices(y, test_size: float, random_state: int):
    idx = pd.RangeIndex(len(y))
    return train_test_split(
        idx, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_improved(config_path: str | Path) -> dict:
    cfg = load_json_config(config_path)
    input_path = resolve_path(cfg["input_path"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "label" in df.columns:
        y = df["label"].values
    else:
        y = encode_labels(df["sentiment"]).values

    test_size = cfg.get("test_size", 0.2)
    random_state = cfg.get("random_state", 42)
    idx_train, idx_test, y_train, y_test = _split_indices(y, test_size, random_state)
    y_res: dict = {}

    text_clean = df["text_clean"].astype(str)
    text_lemm = (
        df["text_lemm"] if "text_lemm" in df.columns else df["text_clean"]
    ).astype(str)

    # --- baseline: TF-IDF (1,2) + LogReg ---
    vec_base = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_base = vec_base.fit_transform(text_clean.iloc[idx_train])
    X_test_base = vec_base.transform(text_clean.iloc[idx_test])
    model_base = LogisticRegression(max_iter=200, n_jobs=-1)
    model_base.fit(X_train_base, y_train)
    y_res["baseline"] = model_base.predict(X_test_base)

    # --- lemmatization + balanced LogReg ---
    vec_lemm = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_lemm = vec_lemm.fit_transform(text_lemm.iloc[idx_train])
    X_test_lemm = vec_lemm.transform(text_lemm.iloc[idx_test])
    model_lemm = LogisticRegression(
        class_weight="balanced", max_iter=200, n_jobs=-1
    )
    model_lemm.fit(X_train_lemm, y_train)
    y_res["baseline + lemmatization"] = model_lemm.predict(X_test_lemm)

    # --- TF-IDF trigrams ---
    vec_tri = TfidfVectorizer(max_features=5000, ngram_range=(1, 3))
    X_train_tri = vec_tri.fit_transform(text_clean.iloc[idx_train])
    X_test_tri = vec_tri.transform(text_clean.iloc[idx_test])
    model_tri = LogisticRegression(
        class_weight="balanced", max_iter=200, n_jobs=-1
    )
    model_tri.fit(X_train_tri, y_train)
    y_res["tf_idf + trigramms"] = model_tri.predict(X_test_tri)

    # --- Random Forest on trigrams ---
    model_rf = RandomForestClassifier(
        class_weight="balanced", n_estimators=100, n_jobs=-1, random_state=random_state
    )
    model_rf.fit(X_train_tri, y_train)
    y_res["random_forest"] = model_rf.predict(X_test_tri)

    # --- best: lemmatized TF-IDF (1,3) + numeric features ---
    missing = [c for c in NUMERIC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(
            f"В обработанных данных нет числовых признаков: {missing}. "
            "Сначала запустите preprocess.py."
        )

    vec_best = TfidfVectorizer(max_features=3000, ngram_range=(1, 3))
    X_tfidf_train = vec_best.fit_transform(text_lemm.iloc[idx_train])
    X_tfidf_test = vec_best.transform(text_lemm.iloc[idx_test])
    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(df.loc[idx_train, NUMERIC_FEATURES])
    X_num_test = scaler.transform(df.loc[idx_test, NUMERIC_FEATURES])
    X_train_best = hstack([X_tfidf_train, csr_matrix(X_num_train)])
    X_test_best = hstack([X_tfidf_test, csr_matrix(X_num_test)])

    model_best = LogisticRegression(
        class_weight="balanced", max_iter=200, n_jobs=-1
    )
    model_best.fit(X_train_best, y_train)
    y_res["baseline + features"] = model_best.predict(X_test_best)
    scores = compare_methods(
        y_res,
        y_test,
        baseline_key="baseline",
        output_path=str(RESULTS_DIR / "results.txt"),
    )

    # Ship the features pipeline for inference (matches notebook best architecture).
    # Rank by score for reporting; artifacts below are always the features model.
    ranked = sorted(
        ((k, v) for k, v in scores.items() if k != "baseline"),
        key=lambda x: x[1],
        reverse=True,
    )
    top_name, top_score = ranked[0]

    # Persist features-model artifacts (used by predict.py / error_analysis.py)
    model_path = resolve_path(cfg["model_path"])
    vectorizer_path = resolve_path(cfg["vectorizer_path"])
    scaler_path = resolve_path(cfg["scaler_path"])
    features_path = resolve_path(cfg["features_path"])
    artifact_path = resolve_path(cfg["artifact_path"])

    joblib.dump(model_best, model_path)
    joblib.dump(vec_best, vectorizer_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(NUMERIC_FEATURES, features_path)

    bundle = {
        "model": model_best,
        "vectorizer": vec_best,
        "scaler": scaler,
        "numeric_features": NUMERIC_FEATURES,
        "text_col": "text_lemm",
        "random_state": random_state,
        "test_size": test_size,
        "scores": scores,
        "best_method": "baseline + features",
        "top_by_score": top_name,
    }
    joblib.dump(bundle, artifact_path)

    print(f"\nЛучший по Macro F1: {top_name} ({top_score:.4f})")
    print(
        f"Модель для инференса: baseline + features "
        f"(Macro F1={scores['baseline + features']:.4f})"
    )
    print(f"Сохранено: {artifact_path}")
    print(f"Сохранено: {model_path}, {vectorizer_path}, {scaler_path}, {features_path}")
    return scores

def main():
    parser = argparse.ArgumentParser(description="Обучение улучшенных классификаторов")
    parser.add_argument(
        "--config",
        default=str(CONFIGS_DIR / "train_improved.json"),
        help="Путь к JSON-конфигу",
    )
    args = parser.parse_args()
    train_improved(args.config)


if __name__ == "__main__":
    main()
