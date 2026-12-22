import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def maximum_cosines(train, synthetic, test):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=2,
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    vectorizer.fit(train)
    reference = normalize(vectorizer.transform(test).astype(float)).T.tocsr()
    queries = normalize(vectorizer.transform(synthetic).astype(float))
    return np.concatenate(
        [
            (queries[i : i + 256] @ reference).max(axis=1).toarray().ravel()
            for i in range(0, len(synthetic), 256)
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", type=Path)
    parser.add_argument("augmented_training", type=Path)
    parser.add_argument("source_manifest", type=Path, nargs="?")
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    if args.splits.is_dir():
        train_path = args.splits / "train_chronological.csv"
        test_path = args.test or (args.splits / "test_chronological.csv")
    else:
        train_path = args.splits
        test_path = args.test or (args.splits.parent / "test_chronological.csv")
    train = pd.read_csv(train_path, keep_default_na=False)
    test = pd.read_csv(test_path, keep_default_na=False)
    bank = pd.read_csv(args.augmented_training, keep_default_na=False)
    extra = bank.iloc[len(train) :]
    if len(extra) == 0:
        raise ValueError("No synthetic rows found after training rows")
    scores = maximum_cosines(train.response, extra.response, test.response)
    print(
        "Synthetic responses",
        len(scores),
        "mean maximum cosine",
        scores.mean(),
        "below .30",
        bool(scores.mean() < 0.30),
    )


if __name__ == "__main__":
    main()
    