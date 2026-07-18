from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def compare_methods(
    predictions: dict,
    y_true,
    baseline_key: str = "baseline",
    output_path: str = "results/results.txt",
    sort_by_score: bool = True,
) -> dict:
    if baseline_key not in predictions:
        raise KeyError(
            f"'{baseline_key}' не найден в predictions. "
            f"Доступные ключи: {list(predictions.keys())}"
        )

    scores = {
        name: f1_score(y_true, y_pred, average="macro")
        for name, y_pred in predictions.items()
    }
    baseline_score = scores[baseline_key]

    other_methods = [k for k in predictions if k != baseline_key]
    if sort_by_score:
        other_methods.sort(key=lambda k: scores[k], reverse=True)
    order = [baseline_key] + other_methods

    rows = []
    for name in order:
        score = scores[name]
        if name == baseline_key:
            improvement = "-"
        else:
            pct = (score - baseline_score) / baseline_score * 100
            sign = "+" if pct >= 0 else ""
            improvement = f"{sign}{pct:.1f}%"
        rows.append((name, score, improvement))

    header = f"| {'Метод':<28} | {'Macro F1':<9} | {'Улучшение':<10} |"
    separator = f"|{'-' * 30}|{'-' * 11}|{'-' * 12}|"
    lines = [header, separator]
    for name, score, improvement in rows:
        lines.append(f"| {name:<28} | {score:<9.4f} | {improvement:<10} |")

    table_str = "\n".join(lines)
    print(table_str)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(table_str, encoding="utf-8")
    return scores


def analyze_errors(
    y_true,
    y_pred,
    texts,
    n_examples: int = 10,
    output_path: str = "results/error_analysis.txt",
    label_names: dict | None = None,
) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    texts = np.asarray(texts)

    error_mask = y_true != y_pred
    error_indices = np.where(error_mask)[0]

    def label(x):
        return label_names[x] if label_names else x

    lines = [
        f"Всего примеров: {len(y_true)}",
        f"Ошибок: {error_mask.sum()} ({error_mask.mean() * 100:.1f}%)",
        "",
        "Распределение ошибок (true -> predicted):",
    ]

    pair_counts = Counter(zip(y_true[error_mask], y_pred[error_mask]))
    for (true_l, pred_l), count in sorted(pair_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {label(true_l)} -> {label(pred_l)}: {count}")

    lines.append("")
    lines.append(f"Примеры ошибок (первые {n_examples}):")
    lines.append("-" * 60)
    for idx in error_indices[:n_examples]:
        lines.append(f"Текст: {texts[idx]}")
        lines.append(f"True: {label(y_true[idx])} | Predicted: {label(y_pred[idx])}")
        lines.append("-" * 60)

    result = "\n".join(lines)
    print(result)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result, encoding="utf-8")

    return pd.DataFrame(
        {
            "text": texts[error_mask],
            "true": y_true[error_mask],
            "predicted": y_pred[error_mask],
        }
    )
