import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}


def clean_text(text: str) -> str:
    """Conservative ABSA cleaning that keeps words carrying sentiment."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " user ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", clean_text(text))


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"text", "aspect", "sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df[list(required)].dropna().drop_duplicates().copy()
    df["text"] = df["text"].map(clean_text)
    df["aspect"] = df["aspect"].map(clean_text)
    df["sentiment"] = df["sentiment"].str.lower().str.strip()
    df = df[df["sentiment"].isin(LABEL_MAP)].reset_index(drop=True)
    return df


def convert_semeval_xml(xml_path: str | Path, csv_path: str | Path) -> pd.DataFrame:
    """Convert SemEval 2014-style aspectTerms XML into the project CSV format."""
    rows = []
    root = ET.parse(xml_path).getroot()
    for sentence in root.iter("sentence"):
        text_node = sentence.find("text")
        if text_node is None or not text_node.text:
            continue
        for term in sentence.findall("./aspectTerms/aspectTerm"):
            polarity = term.attrib.get("polarity", "").lower()
            if polarity in LABEL_MAP:
                rows.append({
                    "text": text_node.text,
                    "aspect": term.attrib.get("term", ""),
                    "sentiment": polarity,
                })
    df = pd.DataFrame(rows)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def stratified_split(df: pd.DataFrame, seed: int = 42):
    """70/15/15 split; falls back safely for very small class counts."""
    stratify = df["sentiment"] if df["sentiment"].value_counts().min() >= 2 else None
    train, temp = train_test_split(df, test_size=0.30, random_state=seed, stratify=stratify)
    temp_stratify = temp["sentiment"] if temp["sentiment"].value_counts().min() >= 2 else None
    val, test = train_test_split(temp, test_size=0.50, random_state=seed, stratify=temp_stratify)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

