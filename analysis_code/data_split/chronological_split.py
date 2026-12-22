import argparse
from pathlib import Path
import numpy as np
import pandas as pd

STRATEGIES = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]


def split_posts(workbook, timestamps):
    rows = pd.read_excel(workbook, keep_default_na=False, engine="openpyxl")
    mapping = (
        pd.read_csv(timestamps)
        .set_index("annotated_row_index", verify_integrity=True)
        .sort_index()
    )
    if (
        not rows.index.equals(mapping.index)
        or not mapping.matched.all()
        or mapping.ambiguous.any()
    ):
        raise ValueError(
            "Each annotated post must have one unambiguous timestamp match."
        )
    if (
        not mapping.matched_all_post_row_index.is_unique
        or mapping.matched_all_post_row_index.isna().any()
    ):
        raise ValueError("Invalid forum row mapping.")
    for field in ["thread_id", "order", "user_id"]:
        np.testing.assert_array_equal(rows[field], mapping[field])
    when = pd.to_datetime(mapping.ts_created, utc=True, errors="raise")
    if when.isna().any():
        raise ValueError("Missing timestamp")
    rows.insert(3, "ts_created", when.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    students = rows.loc[rows.role.eq("Student")]
    if students.groupby("thread_id").user_id.nunique().ne(1).any():
        raise ValueError("A thread has multiple focal students.")
    owners = students.drop_duplicates("thread_id").set_index("thread_id").user_id
    entry = (
        students.groupby("user_id", sort=False)
        .ts_created.min()
        .sort_values(kind="stable")
    )
    rows = rows.loc[rows.response.fillna("").astype(str).str.strip().ne("")].copy()
    rows["annotated_row_index"] = rows.index
    for label in STRATEGIES:
        if not rows[label].isin([0, 1]).all():
            raise ValueError(f"Invalid annotations for {label}")
        rows[label] = rows[label].astype(int)
    rows["student_id"] = rows.thread_id.map(owners).astype("int64")
    rows["student_entry_time"] = rows.student_id.map(entry)
    totals = rows.student_id.value_counts().reindex(entry.index, fill_value=0).cumsum()
    i, j = [
        np.argmin(np.abs(totals.to_numpy() - len(rows) * target)) + 1
        for target in (0.8, 0.9)
    ]
    groups = pd.Series("test", index=entry.index)
    groups.iloc[:i] = "train"
    groups.iloc[i:j] = "validation"
    rows["split"] = rows.student_id.map(groups)
    if rows.split.isna().any() or rows.student_entry_time.isna().any():
        raise ValueError("Unassigned posts")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("timestamp_mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frame = split_posts(args.workbook, args.timestamp_mapping)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ("train", "validation", "test"):
        part = frame[frame.split == name]
        part.to_csv(
            args.output / f"{name}_chronological.csv",
            index=False,
            mode="x",
            lineterminator="\n",
        )
    fields = [
        "annotated_row_index",
        "thread_id",
        "order",
        "user_id",
        "role",
        "student_id",
        "ts_created",
        "student_entry_time",
        "split",
        *STRATEGIES,
    ]
    frame[fields].to_csv(
        args.output / "chronological_split_manifest.csv",
        index=False,
        mode="x",
        lineterminator="\n",
    )


if __name__ == "__main__":
    main()
    