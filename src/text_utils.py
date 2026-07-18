from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

NUMERIC_FEATURES = [
    "text_length",
    "word_count",
    "exclamation_count",
    "caps_ratio",
    "repeated_chars_count",
]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def caps_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def repeated_chars_count(text: str) -> int:
    return len(re.findall(r"([^\s])\1{2,}", text))


@lru_cache(maxsize=1)
def get_nlp():
    import spacy

    return spacy.load("en_core_web_sm")


@lru_cache(maxsize=1)
def _nltk_lemmatizer():
    import nltk
    from nltk.stem import WordNetLemmatizer

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    return WordNetLemmatizer()


def lemmatize(text: str) -> str:
    """Лемматизация через spaCy; fallback на NLTK WordNet, если модель не установлена."""
    try:
        doc = get_nlp()(text)
        return " ".join(token.lemma_ for token in doc)
    except OSError:
        lemmatizer = _nltk_lemmatizer()
        return " ".join(lemmatizer.lemmatize(tok) for tok in text.split())


def add_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["word_count_clean"] = df["text_clean"].str.split().str.len()
    df["char_count"] = df["text_clean"].str.len()
    df["exclamation_count"] = df["text"].str.count("!")
    df["question_count"] = df["text"].str.count(r"\?")
    df["repeated_chars_count"] = df["text"].apply(repeated_chars_count)
    df["caps_ratio"] = df["text"].apply(caps_ratio)
    return df


def encode_labels(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)
    return series.map(LABEL_TO_ID)


def preprocess_dataframe(df: pd.DataFrame, with_lemmas: bool = True) -> pd.DataFrame:
    """Полная предобработка: очистка, опциональная лемматизация, признаки, метки."""
    df = df.copy()
    if "text" not in df.columns and "Sentence" in df.columns:
        df = df.rename(columns={"Sentence": "text", "Sentiment": "sentiment"})

    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str)
    df["text_clean"] = df["text"].apply(clean_text)
    df = df[df["text_clean"].str.len() > 0].reset_index(drop=True)

    if with_lemmas:
        df["text_lemm"] = df["text_clean"].apply(lemmatize)

    df = add_numeric_features(df)

    if "sentiment" in df.columns:
        df["label"] = encode_labels(df["sentiment"])
        df = df.dropna(subset=["label"]).reset_index(drop=True)
        df["label"] = df["label"].astype(int)

    return df


def preprocess_texts(texts) -> pd.DataFrame:
    """Предобработка сырых текстов для инференса (те же шаги, что при обучении)."""
    if isinstance(texts, str):
        texts = [texts]
    df = pd.DataFrame({"text": texts})
    return preprocess_dataframe(df, with_lemmas=True)
