import argparse
import csv
import sre_parse
from pathlib import Path
from functools import lru_cache
import numpy as np
import spacy

csv.field_size_limit(16 * 1024 * 1024)
english = spacy.blank("en")
tok = english.tokenizer


original = tok.suffix_search
longest = 0
for rule in english.Defaults.suffixes:
    if rule == r"\.\.+":
        continue
    longest = max(longest, sre_parse.parse(rule).getwidth()[1])
assert longest < 64


def bounded_suffix(text):
    if len(text) < 256:
        return original(text)
    end_of_stem = len(text.rstrip(".")) if text.endswith("..") else len(text)
    return original(text, max(0, end_of_stem - longest - 3))


for word in [
    "a" * 300 + "...",
    "9" * 500 + "km",
    "x" * 900 + "?",
    "." * 400,
    "a" * 99 + "Z.",
]:
    a, b = original(word), bounded_suffix(word)
    assert (a.span() if a else None) == (b.span() if b else None)
tok.suffix_search = bounded_suffix


@lru_cache(maxsize=8192)
def lexical_counts(text):
    words = [t.text.lower() for t in tok(text) if not t.is_punct and not t.is_space]
    return len(words), len(set(words))


assert lexical_counts("Math, math! 2") == (3, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("forum_csv", type=Path)
    parser.add_argument("word_counts_npz", type=Path)
    args = parser.parse_args()
    records = []
    with args.forum_csv.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["name"] == "Student":
                records.append((i, *lexical_counts(row["content"])))
    with args.word_counts_npz.open("xb") as output:
        np.savez_compressed(output, counts=np.asarray(records, dtype=np.int32))


if __name__ == "__main__":
    main()