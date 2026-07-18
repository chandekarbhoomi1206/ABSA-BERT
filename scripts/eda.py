import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import load_csv, tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/semeval2014_absa.csv")
    parser.add_argument("--output", default="outputs/eda")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    df = load_csv(args.data)
    df["text_length"] = df.text.map(lambda value: len(tokenize(value)))
    print(df.describe(include="all").to_string())
    print("\nSentiment distribution:\n", df.sentiment.value_counts())
    print("\nMost frequent aspects:\n", df.aspect.value_counts().head(10))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=df, x="sentiment", order=["negative", "neutral", "positive"], ax=axes[0])
    axes[0].set_title("Sentiment Class Distribution")
    sns.histplot(data=df, x="text_length", hue="sentiment", multiple="stack", ax=axes[1])
    axes[1].set_title("Sentence Length Distribution")
    fig.tight_layout()
    fig.savefig(output / "dataset_analysis.png", dpi=160)


if __name__ == "__main__":
    main()
