import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]
MODELS = [
    "Random Forest",
    "Naïve Bayes",
    "XGBoost",
    "BERT",
    "RoBERTa",
    "XLNet",
    "Llama 3.2 3B",
]
MODEL_ALIASES = {
    "random_forest": "Random Forest",
    "naive_bayes": "Naïve Bayes",
    "xgboost": "XGBoost",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "xlnet": "XLNet",
    "llama32_3b": "Llama 3.2 3B",
}


def by_student(y, d, ids):
    return np.column_stack(
        [np.bincount(ids, weights=v.sum(axis=1)) for v in (2 * y * d, y + d)]
    )


def paired(u, v, draws, swaps):
    u, v = np.broadcast_arrays(u, v)
    g, n, _ = u.shape

    def score(x):
        return np.divide(
            x[..., 0],
            x[..., 1],
            out=np.zeros_like(x[..., 0], dtype=float),
            where=x[..., 1] > 0,
        )

    def ratio(x):
        return score(x).mean(-1)

    def sample(weights, x):
        return (weights @ x.reshape(g, -1)).reshape(len(weights), n, 2)

    a, b = u.sum(0), v.sum(0)
    delta = ratio(b) - ratio(a)
    ci = np.quantile(ratio(sample(draws, v)) - ratio(sample(draws, u)), [0.025, 0.975])
    changes = sample(swaps, v - u)
    simulated = ratio(b - changes) - ratio(a + changes)
    p = (1 + np.count_nonzero(abs(simulated) >= abs(delta) - 1e-13)) / (
        1 + len(simulated)
    )
    result = dict(
        original=ratio(a), treatment=ratio(b), gain=delta, lo=ci[0], hi=ci[1], p=p
    )
    if n > 1:
        for k, x in (
            ("original", score(a)),
            ("treatment", score(b)),
            ("gain", score(b) - score(a)),
        ):
            result[k + "_sd"] = x.std(ddof=1)
    return result


def evaluate(frame):
    true = ["true_" + l for l in LABELS]
    pred = ["pred_" + l for l in LABELS]
    if "split" in frame and not frame.split.eq("test").all():
        raise ValueError("Only test decisions are expected")
    if (
        not frame[true + pred].isin([0, 1]).all().all()
        or frame[["model", "condition", "seed", "student_cluster_id", "source_index"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Invalid prediction records")
    frame = frame.assign(model=frame["model"].replace(MODEL_ALIASES))
    ref = None
    store = {}
    for key, part in frame.groupby(["model", "condition", "seed"], sort=False):
        part = part.set_index("source_index", verify_integrity=True).sort_index()
        actual = part[["student_cluster_id", *true]]
        if ref is None:
            ref = actual
            ids, groups = pd.factorize(ref.student_cluster_id, sort=True)
            g = len(groups)
            sample = np.random.default_rng(20260904).integers(0, g, size=(1000, g))
            draws = np.array([np.bincount(row, minlength=g) for row in sample], float)
            swaps = (
                np.random.default_rng(20261213)
                .integers(0, 2, size=(49999, g), dtype=np.int8)
                .astype(float)
            )
        else:
            pd.testing.assert_frame_equal(ref, actual)
        store[key] = by_student(part[true].to_numpy(int), part[pred].to_numpy(int), ids)

    def compare(model, arm, seeds):
        def block(cond):
            return np.stack([store[model, cond, s] for s in seeds], axis=1)

        return paired(block("original"), block(arm), draws, swaps)

    present = set(frame["condition"].unique())
    if "original" not in present:
        raise ValueError("Missing 'original' baseline condition in predictions")
    arms = [arm for arm in ("augmented", "SMOTE") if arm in present]
    if not arms:
        raise ValueError("No treatment condition ('augmented' or 'SMOTE') found in predictions")

    comparisons = []
    seeds = [42, 43, 44, 45, 46]
    for arm in arms:
        rows = [
            dict(model=model, condition=arm, **compare(model, arm, seeds))
            for model in MODELS
        ]
        for row, adj in zip(
            rows, multipletests([r["p"] for r in rows], method="holm")[1]
        ):
            row["holm_p"] = adj
        comparisons.extend(rows)
    return pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("final_test_decisions_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.final_test_decisions_csv, dtype={"student_cluster_id": str})
    paired_results = evaluate(data)
    args.output.mkdir(exist_ok=True, parents=True)
    paired_results.to_csv(args.output / "paired_comparisons.csv", mode="x", index=False)


if __name__ == "__main__":
    main()
    