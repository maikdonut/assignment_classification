import json
from pathlib import Path

import pandas as pd

from src.paths import PROJECT_ROOT, RAW_DATA_PATH


def load_json_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_raw_dataframe(csv_path: str | Path | None = None) -> pd.DataFrame:
    path = resolve_path(csv_path) if csv_path else RAW_DATA_PATH
    df = pd.read_csv(path)
    rename_map = {}
    if "Sentence" in df.columns:
        rename_map["Sentence"] = "text"
    if "Sentiment" in df.columns:
        rename_map["Sentiment"] = "sentiment"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df
