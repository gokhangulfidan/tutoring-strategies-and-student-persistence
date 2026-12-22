from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits


STUDENT_ID_SALT = bytes.fromhex("6368726f6e6f6c6f676963616c2d626173656c696e652d73747564656e743a")
LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]
LABEL_DISPLAY = {
    "cognitive_scaffolding": "Cognitive Scaffolding",
    "affective_support": "Affective Support",
    "metacognitive_support": "Metacognitive Support",
    "direct_guidance": "Direct Guidance",
    "regarding_tutoring": "Regarding Tutoring",
}
MODEL_NAMES = ("random_forest", "naive_bayes", "xgboost")
MODEL_MODULES = {
    "random_forest": "random_forest",
    "naive_bayes": "naive_bayes",
    "xgboost": "xgboost_model",
}
EXPECTED_FILENAMES = {
    "validation": "validation_chronological.csv",
    "test": "test_chronological.csv",
}
ALLOWED_TRAIN_FILENAMES = (
    "train_chronological.csv",
    "train_chronological_augmented.csv",
)
TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "max_features": 30000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "norm": "l2",
    "lowercase": True,
    "stop_words": None,
    "token_pattern": r"(?u)\b\w+\b",
    "use_idf": True,
    "smooth_idf": True,
}
CONDITION = "augmented"
THRESHOLD_METHOD = (
    "per-label maximum validation positive-class F1; probability >= threshold; "
    "largest threshold wins exact ties"
)
CSV_OPTIONS = {"index": False, "lineterminator": "\n", "float_format": "%.17g"}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def package_versions() -> dict[str, str]:
    values = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import xgboost

        values["xgboost"] = xgboost.__version__
    except ImportError:
        values["xgboost"] = "not installed"
    return values


def parse_args(description: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory outside the source tree.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260904)
    args = parser.parse_args()
    require(args.seeds == [42, 43, 44, 45, 46], "Final runs require seeds 42 43 44 45 46 in order.")
    require(1 <= args.jobs <= 8, "Use 1-8 CPU threads.")
    require(
        args.bootstrap_replicates == 1000,
        "Final benchmark requires exactly 1,000 bootstrap replicates.",
    )
    require(args.bootstrap_seed >= 0, "Bootstrap seed must be nonnegative.")
    source_root = Path(__file__).resolve().parent.parent
    output = args.output_dir.resolve()
    require(
        output != source_root and source_root not in output.parents,
        "Set the output directory outside the source tree.",
    )
    return args


def source_column(path: Path) -> str:
    columns = set(pd.read_csv(path, nrows=0).columns)
    for candidate in ("annotated_row_index", "source_id"):
        if candidate in columns:
            return candidate
    raise ValueError(f"{path.name} needs annotated_row_index or source_id.")


def read_partition(path: Path, expected_split: str, metadata_only: bool = False) -> pd.DataFrame:
    source = source_column(path)
    required = [source, "student_id", "thread_id", "response", "split", *LABELS]
    columns = set(pd.read_csv(path, nrows=0).columns)
    require(
        set(required).issubset(columns),
        "Missing required columns: " + ", ".join(sorted(set(required) - columns)),
    )
    selected = [source, "student_id", "thread_id", "split"] if metadata_only else required
    string_columns = [column for column in selected if column not in LABELS]
    frame = pd.read_csv(
        path,
        usecols=selected,
        dtype={column: str for column in string_columns},
        keep_default_na=False,
    ).rename(columns={source: "source_index"})
    require(len(frame) > 0, f"Empty {expected_split} partition.")
    require(frame["split"].eq(expected_split).all(), f"{expected_split} split column mismatch.")
    if expected_split == "train":
        non_blank_source = frame["source_index"].str.strip().ne("")
        require(
            frame.loc[non_blank_source, "source_index"].is_unique,
            f"Duplicate non-blank source/index within {expected_split}.",
        )
    else:
        require(frame["source_index"].is_unique, f"Duplicate source/index within {expected_split}.")
        for column in ("source_index", "student_id", "thread_id"):
            require(frame[column].str.strip().ne("").all(), f"Empty {column} in {expected_split}.")
    if not metadata_only:
        require(frame["response"].str.strip().ne("").all(), f"Empty response in {expected_split}.")
        require(
            frame[LABELS].isin([0, 1]).all().all(), f"Missing/nonbinary target in {expected_split}."
        )
    return frame


def _full_row_hashes(path: Path) -> set[int]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    comparable = frame.drop(columns=["split"], errors="ignore")
    return set(pd.util.hash_pandas_object(comparable, index=False).astype("uint64").tolist())


def input_audit(args: argparse.Namespace) -> dict[str, object]:
    paths = {name: getattr(args, name).resolve() for name in ("train", "validation", "test")}
    for name, path in paths.items():
        require(path.is_file(), f"Missing {name} input: {path}")
        if name == "train":
            require(
                path.name in ALLOWED_TRAIN_FILENAMES,
                f"Expected one of {ALLOWED_TRAIN_FILENAMES}, got {path.name}.",
            )
            require(
                not all((path.parent / candidate).exists() for candidate in ALLOWED_TRAIN_FILENAMES),
                "Both train_chronological.csv and train_chronological_augmented.csv are present.",
            )
        else:
            require(
                path.name == EXPECTED_FILENAMES[name],
                f"Expected final {EXPECTED_FILENAMES[name]}, got {path.name}.",
            )

    frames = {name: read_partition(path, name) for name, path in paths.items()}
    source_columns = {name: source_column(path) for name, path in paths.items()}
    require(
        len(set(source_columns.values())) == 1, "Partitions use inconsistent source/index columns."
    )

    counts = {name: len(frame) for name, frame in frames.items()}
    overlaps: dict[str, int] = {}
    for left, right in combinations(frames, 2):
        for column in ("source_index", "student_id", "thread_id"):
            left_values = {value for value in frames[left][column] if value.strip()}
            right_values = {value for value in frames[right][column] if value.strip()}
            count = len(left_values & right_values)
            overlaps[f"{left}_vs_{right}_{column}"] = count
            require(count == 0, f"{column} overlap between {left} and {right}.")

    row_hashes = {name: _full_row_hashes(path) for name, path in paths.items()}
    exact_row_overlap = {}
    for left, right in combinations(row_hashes, 2):
        count = len(row_hashes[left] & row_hashes[right])
        exact_row_overlap[f"{left}_vs_{right}"] = count
        require(
            count == 0, f"Exact duplicated rows across {left} and {right} (excluding split column)."
        )

    label_support = {
        name: {label: int(frame[label].sum()) for label in LABELS} for name, frame in frames.items()
    }
    result = {
        "status": "passed",
        "files": {name: path.name for name, path in paths.items()},
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "rows": counts,
        "students": {
            name: frame.loc[frame.student_id.str.strip().ne(""), "student_id"].nunique()
            for name, frame in frames.items()
        },
        "threads": {
            name: frame.loc[frame.thread_id.str.strip().ne(""), "thread_id"].nunique()
            for name, frame in frames.items()
        },
        "source_column": next(iter(source_columns.values())),
        "labels": LABELS,
        "label_support": label_support,
        "identity_overlaps": overlaps,
        "exact_row_overlap_excluding_split": exact_row_overlap,
        "feature_columns": ["response"],
        "excluded_from_features": "all columns other than response",
        "split_creation_performed": False,
        "resampling_performed": False,
        "augmentation_performed": True,
        "validation_rebalanced": False,
        "test_rebalanced": False,
        "tfidf_fit_partition": "train only",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


def fixed_model_configs() -> dict[str, dict[str, object]]:
    return {name: importlib.import_module(MODEL_MODULES[name]).CONFIG for name in MODEL_NAMES}


def experiment_protocol(args: argparse.Namespace, audit: dict[str, object]) -> dict[str, object]:
    code_dir = Path(__file__).resolve().parent
    value = {
        "protocol_version": f"final_chronological_classical_{CONDITION}",
        "condition": CONDITION,
        "input": audit,
        "labels_in_order": LABELS,
        "features": {
            "predictive_column": "response",
            "tfidf": TFIDF_CONFIG,
            "dtype": "float32",
            "sparse_format": "CSR",
            "fit_partition": "train only",
        },
        "fixed_model_configs": fixed_model_configs(),
        "threshold_method": THRESHOLD_METHOD,
        "threshold_partition": "validation only",
        "test_role": "one frozen evaluation after thresholds",
        "seeds": args.seeds,
        "naive_bayes_note": "deterministic; repeated across five run IDs for output consistency",
        "jobs": args.jobs,
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "unit": "test student",
            "method": "percentile",
            "confidence": 0.95,
            "shared_draws": True,
        },
        "versions": package_versions(),
        "code_sha256": {path.name: sha256(path) for path in sorted(code_dir.glob("*.py"))},
    }
    return json.loads(json.dumps(value, default=str))


def lock_protocol(args: argparse.Namespace, audit: dict[str, object]) -> dict[str, object]:
    value = experiment_protocol(args, audit)
    path = args.output_dir / "artifacts" / "experiment_protocol.json"
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))

        prior["input"].pop("checked_at_utc", None)
        comparison = json.loads(json.dumps(value))
        comparison["input"].pop("checked_at_utc", None)
        require(
            prior == comparison,
            "Existing output uses a different protocol, code, environment, or data.",
        )
    else:
        write_json(path, value)
    return value


def build_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(dtype=np.float32, **TFIDF_CONFIG)


def build_feature_matrices(
    train_text: pd.Series,
    validation_text: pd.Series,
    test_text: pd.Series | None = None,
) -> tuple[TfidfVectorizer, object, object, object | None]:
    vectorizer = build_tfidf_vectorizer()
    train_matrix = vectorizer.fit_transform(train_text).tocsr()
    validation_matrix = vectorizer.transform(validation_text).tocsr()
    test_matrix = None if test_text is None else vectorizer.transform(test_text).tocsr()
    return vectorizer, train_matrix, validation_matrix, test_matrix


def select_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    thresholds = []
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        require(0 < truth.sum() < len(truth), f"Validation label {label} needs both classes.")
        precision, recall, candidates = precision_recall_curve(truth, probabilities[:, index])
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros(len(candidates)),
            where=(precision[:-1] + recall[:-1]) > 0,
        )

        best = np.flatnonzero(f1 == f1.max())[-1]
        thresholds.append(float(candidates[best]))
    return np.asarray(thresholds)


class MetricEngine:
    def __init__(self, y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray):
        self.y = np.asarray(y_true, dtype=np.int8)
        self.p = np.asarray(probabilities, dtype=float)
        require(
            self.y.shape == self.p.shape and self.y.shape[1] == len(LABELS),
            "Unexpected prediction shape.",
        )
        require(np.isfinite(self.p).all(), "Non-finite probabilities.")
        require(((self.p >= 0) & (self.p <= 1)).all(), "Probabilities outside [0, 1].")
        self.pred = self.p >= np.asarray(thresholds)[None, :]
        self.rank_cache = []
        pairs = [(self.y[:, k], self.p[:, k]) for k in range(len(LABELS))]
        pairs.append((self.y.ravel(), self.p.ravel()))
        for truth, scores in pairs:
            order = np.argsort(-scores, kind="stable")
            ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order) - 1]
            self.rank_cache.append((order, ends, truth[order]))

    @staticmethod
    def _ranking(
        cache: tuple[np.ndarray, np.ndarray, np.ndarray], weights: np.ndarray
    ) -> tuple[float, float, float]:
        order, ends, truth = cache
        ordered_weight = weights[order]
        tp = np.cumsum(ordered_weight * truth)[ends]
        fp = np.cumsum(ordered_weight * (1 - truth))[ends]
        positive = tp[-1]
        negative = fp[-1]
        if positive == 0:
            return np.nan, np.nan, np.nan
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = tp / positive
        average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

        pr_auc = float(np.trapz(np.r_[1.0, precision], np.r_[0.0, recall]))
        if negative == 0:
            return np.nan, average_precision, pr_auc
        roc_auc = float(np.trapz(np.r_[0.0, recall], np.r_[0.0, fp / negative]))
        return roc_auc, average_precision, pr_auc

    def evaluate(self, weights: np.ndarray | None = None) -> dict[tuple[str, str, str, str], float]:
        row_weights = np.ones(len(self.y)) if weights is None else np.asarray(weights, dtype=float)
        require(
            len(row_weights) == len(self.y) and row_weights.sum() > 0 and (row_weights >= 0).all(),
            "Invalid evaluation weights.",
        )
        y, pred = self.y, self.pred
        weighted = row_weights[:, None]
        tp = np.sum(weighted * (y & pred), axis=0)
        fp = np.sum(weighted * ((1 - y) & pred), axis=0)
        tn = np.sum(weighted * ((1 - y) & (~pred)), axis=0)
        fn = np.sum(weighted * (y & (~pred)), axis=0)
        support = tp + fn
        predicted_positive = tp + fp
        precision = np.divide(
            tp, predicted_positive, out=np.zeros(len(LABELS)), where=predicted_positive > 0
        )
        recall = np.divide(tp, support, out=np.zeros(len(LABELS)), where=support > 0)
        f1 = np.divide(
            2 * tp,
            support + predicted_positive,
            out=np.zeros(len(LABELS)),
            where=(support + predicted_positive) > 0,
        )

        values: dict[tuple[str, str, str, str], float] = {}
        for metric, per_label in (("precision", precision), ("recall", recall), ("f1", f1)):
            denominator = {
                "precision": predicted_positive.sum(),
                "recall": support.sum(),
                "f1": support.sum() + predicted_positive.sum(),
            }[metric]
            numerator = tp.sum() * (2 if metric == "f1" else 1)
            values[("aggregate", "all", metric, "micro")] = float(
                numerator / denominator if denominator else 0
            )
            values[("aggregate", "all", metric, "macro")] = float(per_label.mean())
            values[("aggregate", "all", metric, "weighted")] = (
                float(np.average(per_label, weights=support)) if support.sum() else 0.0
            )
            for k, label in enumerate(LABELS):
                values[("label", label, metric, "binary")] = float(per_label[k])

        ranks = [self._ranking(self.rank_cache[k], row_weights) for k in range(len(LABELS))]
        micro_rank = self._ranking(self.rank_cache[-1], np.repeat(row_weights, len(LABELS)))
        for rank_index, metric in enumerate(("roc_auc", "average_precision", "pr_auc_trapezoidal")):
            label_values = np.asarray([rank[rank_index] for rank in ranks], dtype=float)
            values[("aggregate", "all", metric, "macro")] = float(np.mean(label_values))
            values[("aggregate", "all", metric, "micro")] = micro_rank[rank_index]
            if metric in ("roc_auc", "average_precision"):
                values[("aggregate", "all", metric, "weighted")] = (
                    float(np.average(label_values, weights=support)) if support.sum() else np.nan
                )
            for k, label in enumerate(LABELS):
                values[("label", label, metric, "binary")] = float(label_values[k])

        values[("aggregate", "all", "hamming_loss", "none")] = float(
            np.sum(weighted * (y != pred)) / (row_weights.sum() * len(LABELS))
        )
        values[("aggregate", "all", "subset_accuracy", "none")] = float(
            np.sum(row_weights * np.all(y == pred, axis=1)) / row_weights.sum()
        )
        for k, label in enumerate(LABELS):
            for metric, number in (
                ("positive_support", support[k]),
                ("predicted_positive", predicted_positive[k]),
                ("tp", tp[k]),
                ("fp", fp[k]),
                ("tn", tn[k]),
                ("fn", fn[k]),
            ):
                values[("label_count", label, metric, "binary")] = float(number)
        return values


def positive_probabilities(models: list[object], matrix: object) -> np.ndarray:
    columns = []
    for model in models:
        classes = list(model.classes_)
        require(1 in classes, "Binary classifier does not expose positive class 1.")
        columns.append(model.predict_proba(matrix)[:, classes.index(1)])
    return np.column_stack(columns)


def train_binary_models(
    module: object,
    seed: int,
    jobs: int,
    train_matrix: object,
    y_train: np.ndarray,
    validation_matrix: object,
    y_validation: np.ndarray,
) -> tuple[list[object], list[dict[str, str]]]:
    models, notes = [], []
    with threadpool_limits(limits=jobs):
        for index, label in enumerate(LABELS):
            require(
                0 < y_train[:, index].sum() < len(y_train),
                f"Training label {label} needs both classes.",
            )
            model = module.build(seed=seed, jobs=jobs)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if module.NAME == "xgboost":
                    model.fit(
                        train_matrix,
                        y_train[:, index],
                        eval_set=[(validation_matrix, y_validation[:, index])],
                        verbose=False,
                    )
                else:
                    model.fit(train_matrix, y_train[:, index])
            notes.extend(
                {"label": label, "category": item.category.__name__, "message": str(item.message)}
                for item in caught
            )
            models.append(model)
    return models, notes


def safe_model_details(models: list[object]) -> dict[str, object]:
    details = {}
    for label, model in zip(LABELS, models):
        params = {}
        for key, value in model.get_params().items():
            if isinstance(value, (np.integer, np.floating)):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                value = None
            params[key] = value
        item = {"classifier_type": type(model).__name__, "parameters": params}
        if hasattr(model, "best_iteration"):
            item["best_iteration_zero_based"] = int(model.best_iteration)
            item["used_tree_count"] = int(model.best_iteration + 1)
        details[label] = item
    return details


def pseudonymous_cluster_ids(frame: pd.DataFrame) -> pd.Series:
    return frame.student_id.map(
        lambda value: hashlib.sha256(STUDENT_ID_SALT + str(value).encode()).hexdigest()[:24]
    )


def save_predictions(
    path: Path,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    model: str,
    seed: int,
    partition: str,
) -> None:
    output = pd.DataFrame(
        {
            "source_index": frame.source_index,
            "student_cluster_id": pseudonymous_cluster_ids(frame),
            "condition": CONDITION,
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "split": partition,
        }
    )
    for index, label in enumerate(LABELS):
        output[f"true_{label}"] = frame[label].to_numpy()
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"pred_{label}"] = (probabilities[:, index] >= thresholds[index]).astype(int)
        output[f"threshold_{label}"] = thresholds[index]
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, **CSV_OPTIONS)


def metrics_records(
    engine: MetricEngine,
    model: str,
    seed: int,
    split: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    common = {
        "condition": CONDITION,
        "model": model,
        "run_id": f"seed_{seed}",
        "seed": seed,
        "split": split,
    }
    values = engine.evaluate()
    aggregate, labels = [], []
    counts = {
        label: {
            metric: int(round(values[("label_count", label, metric, "binary")]))
            for metric in ("positive_support", "predicted_positive", "tp", "fp", "tn", "fn")
        }
        for label in LABELS
    }
    for (scope, label, metric, averaging), value in values.items():
        if scope == "aggregate":
            aggregate.append({**common, "metric": metric, "averaging": averaging, "value": value})
        elif scope == "label":
            labels.append(
                {
                    **common,
                    "label": label,
                    "metric": metric,
                    "averaging": averaging,
                    "value": value,
                    **counts[label],
                }
            )
    return aggregate, labels


def bootstrap_plan(
    test: pd.DataFrame, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    clusters = pseudonymous_cluster_ids(test)
    groups = sorted(clusters.unique())
    codes = pd.Categorical(clusters, categories=groups).codes
    require(len(groups) >= 2, "Student bootstrap requires at least two test students.")
    rng = np.random.default_rng(args.bootstrap_seed)
    draws = rng.integers(0, len(groups), size=(args.bootstrap_replicates, len(groups)))
    counts = np.asarray([np.bincount(row, minlength=len(groups)) for row in draws], dtype=np.int32)
    path = args.output_dir / "artifacts" / "bootstrap_student_draws.npz"
    np.savez_compressed(
        path,
        pseudonymous_student_groups=np.asarray(groups),
        cluster_multiplicities=counts,
        seed=np.asarray(args.bootstrap_seed),
        unit=np.asarray("test_student"),
    )
    write_json(
        args.output_dir / "artifacts" / "bootstrap_student_draws_metadata.json",
        {
            "file": path.name,
            "sha256": sha256(path),
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "student_clusters": len(groups),
            "messages": len(test),
            "sampling": "sample test students with replacement; include all messages with multiplicity",
            "reusable_for_paired_conditions": True,
            "contains_direct_student_ids": False,
        },
    )
    return codes, counts, groups


def ci_records(
    samples: np.ndarray,
    point: np.ndarray,
    keys: list[tuple[str, str, str, str]],
    model: str,
    run_id: str,
    seed: int | None,
) -> list[dict[str, object]]:
    rows = []
    for index, (scope, label, metric, averaging) in enumerate(keys):
        values = samples[:, index]
        valid = values[np.isfinite(values)]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        rows.append(
            {
                "condition": CONDITION,
                "model": model,
                "run_id": run_id,
                "seed": seed,
                "split": "test",
                "scope": scope,
                "label": label,
                "metric": metric,
                "averaging": averaging,
                "estimate": point[index],
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence": 0.95,
                "bootstrap_unit": "student",
                "method": "percentile",
                "n_replicates": len(samples),
                "n_valid": len(valid),
                "n_invalid": len(samples) - len(valid),
                "estimand": "mean of separate run metrics"
                if run_id == "mean_of_runs"
                else "fixed fitted run",
            }
        )
    return rows


def bootstrap_intervals(
    engine: MetricEngine,
    codes: np.ndarray,
    counts: np.ndarray,
    model: str,
    seed: int,
) -> tuple[list[dict[str, object]], np.ndarray, list[tuple[str, str, str, str]], np.ndarray]:
    point_values = engine.evaluate()
    keys = [key for key in point_values if key[0] != "label_count"]
    samples = np.empty((len(counts), len(keys)), dtype=float)
    for replicate, draw in enumerate(counts):
        values = engine.evaluate(draw[codes])
        samples[replicate] = [values[key] for key in keys]
    point = np.asarray([point_values[key] for key in keys])
    rows = ci_records(samples, point, keys, model, f"seed_{seed}", seed)
    return rows, samples, keys, point


def prepare_features(
    args: argparse.Namespace, audit: dict[str, object]
) -> tuple[pd.DataFrame, pd.DataFrame, object, object]:
    train = read_partition(args.train, "train")
    validation = read_partition(args.validation, "validation")
    vectorizer, train_matrix, validation_matrix, _ = build_feature_matrices(
        train.response, validation.response
    )
    feature_path = args.output_dir / "artifacts" / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, feature_path, compress=3)
    manifest = {
        "tfidf_config": TFIDF_CONFIG,
        "fit_partition": "train only",
        "fit_rows": len(train),
        "validation_transform_rows": len(validation),
        "test_accessed_during_fit": False,
        "feature_count": train_matrix.shape[1],
        "train_shape": list(train_matrix.shape),
        "validation_shape": list(validation_matrix.shape),
        "train_nonzero": int(train_matrix.nnz),
        "validation_nonzero": int(validation_matrix.nnz),
        "dtype": str(train_matrix.dtype),
        "format": train_matrix.getformat(),
        "vectorizer_file": feature_path.name,
        "vectorizer_sha256": sha256(feature_path),
        "input_sha256": audit["sha256"],
    }
    write_json(args.output_dir / "artifacts" / "tfidf_manifest.json", manifest)
    return train, validation, train_matrix, validation_matrix


def fit_all_models(
    args: argparse.Namespace,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    train_matrix: object,
    validation_matrix: object,
) -> None:
    y_train = train[LABELS].to_numpy(dtype=np.int8)
    y_validation = validation[LABELS].to_numpy(dtype=np.int8)
    frozen_files = []
    for model_name in MODEL_NAMES:
        module = importlib.import_module(MODEL_MODULES[model_name])
        model_dir = args.output_dir / "artifacts" / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            run_start = time.perf_counter()
            print(
                f"{model_name} seed {seed}: fitting five independent binary classifiers", flush=True
            )
            models, notes = train_binary_models(
                module, seed, args.jobs, train_matrix, y_train, validation_matrix, y_validation
            )
            fit_seconds = time.perf_counter() - run_start
            prediction_start = time.perf_counter()
            validation_probabilities = positive_probabilities(models, validation_matrix)
            thresholds = select_thresholds(y_validation, validation_probabilities)
            validation_prediction_seconds = time.perf_counter() - prediction_start
            run_id = f"seed_{seed}"
            model_path = model_dir / f"{run_id}.joblib"
            joblib.dump(models, model_path, compress=3)
            prediction_path = (
                args.output_dir / "predictions" / f"{model_name}_{run_id}_validation.csv"
            )
            save_predictions(
                prediction_path,
                validation,
                validation_probabilities,
                thresholds,
                model_name,
                seed,
                "validation",
            )
            fit_validation_freeze_seconds = time.perf_counter() - run_start
            manifest_path = model_dir / f"{run_id}_fit_manifest.json"
            write_json(
                manifest_path,
                {
                    "model": model_name,
                    "run_id": run_id,
                    "seed": seed,
                    "fixed_config": module.CONFIG,
                    "thresholds": dict(zip(LABELS, thresholds.tolist())),
                    "threshold_selection_partition": "validation",
                    "threshold_method": THRESHOLD_METHOD,
                    "classifiers": safe_model_details(models),
                    "fit_seconds": fit_seconds,
                    "validation_prediction_seconds": validation_prediction_seconds,
                    "fit_validation_freeze_seconds": fit_validation_freeze_seconds,
                    "warnings": notes,
                    "model_file": str(model_path.relative_to(args.output_dir)),
                    "model_sha256": sha256(model_path),
                    "validation_predictions": str(prediction_path.relative_to(args.output_dir)),
                    "validation_predictions_sha256": sha256(prediction_path),
                    "naive_bayes_deterministic_repetition": model_name == "naive_bayes",
                },
            )
            frozen_files.extend([model_path, prediction_path, manifest_path])
            print(f"{model_name} seed {seed}: validation thresholds frozen", flush=True)
            del models
            gc.collect()
    write_json(
        args.output_dir / "artifacts" / "all_fits_frozen_before_test.json",
        {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": list(MODEL_NAMES),
            "seeds": args.seeds,
            "run_count": len(MODEL_NAMES) * len(args.seeds),
            "validation_thresholds_frozen": True,
            "test_model_selection_performed": False,
            "artifact_sha256": {
                str(path.relative_to(args.output_dir)): sha256(path) for path in frozen_files
            },
        },
    )


def evaluate_all_models(args: argparse.Namespace) -> None:
    frozen_path = args.output_dir / "artifacts" / "all_fits_frozen_before_test.json"
    require(
        frozen_path.exists(),
        "All model fits and validation thresholds must be frozen before test evaluation.",
    )
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for relative, expected in frozen["artifact_sha256"].items():
        require(
            sha256(args.output_dir / relative) == expected, f"Frozen artifact changed: {relative}"
        )

    test = read_partition(args.test, "test")
    vectorizer_path = args.output_dir / "artifacts" / "tfidf_vectorizer.joblib"
    vectorizer = joblib.load(vectorizer_path)
    test_matrix = vectorizer.transform(test.response).tocsr()
    y_test = test[LABELS].to_numpy(dtype=np.int8)
    codes, counts, groups = bootstrap_plan(test, args)

    all_aggregate, all_labels, all_thresholds, all_ci, all_runtime = [], [], [], [], []
    for model_name in MODEL_NAMES:
        model_samples, model_points = [], []
        keys = None
        for seed in args.seeds:
            run_id = f"seed_{seed}"
            manifest_path = (
                args.output_dir / "artifacts" / model_name / f"{run_id}_fit_manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            require(
                sha256(args.output_dir / manifest["model_file"]) == manifest["model_sha256"],
                "Model hash mismatch.",
            )
            thresholds = np.asarray([manifest["thresholds"][label] for label in LABELS])
            models = joblib.load(args.output_dir / manifest["model_file"])

            test_start = time.perf_counter()
            with threadpool_limits(limits=args.jobs):
                test_probabilities = positive_probabilities(models, test_matrix)
            prediction_path = args.output_dir / "predictions" / f"{model_name}_{run_id}_test.csv"
            save_predictions(
                prediction_path, test, test_probabilities, thresholds, model_name, seed, "test"
            )
            test_engine = MetricEngine(y_test, test_probabilities, thresholds)
            aggregate, labels = metrics_records(test_engine, model_name, seed, "test")
            all_aggregate.extend(aggregate)
            all_labels.extend(labels)

            validation_predictions = pd.read_csv(
                args.output_dir / manifest["validation_predictions"], float_precision="round_trip"
            )
            y_validation = validation_predictions[[f"true_{label}" for label in LABELS]].to_numpy(
                dtype=np.int8
            )
            p_validation = validation_predictions[[f"prob_{label}" for label in LABELS]].to_numpy()
            aggregate, labels = metrics_records(
                MetricEngine(y_validation, p_validation, thresholds), model_name, seed, "validation"
            )
            all_aggregate.extend(aggregate)
            all_labels.extend(labels)
            for label in LABELS:
                all_thresholds.append(
                    {
                        "condition": CONDITION,
                        "model": model_name,
                        "run_id": run_id,
                        "seed": seed,
                        "label": label,
                        "threshold": manifest["thresholds"][label],
                        "selection_partition": "validation",
                        "method": THRESHOLD_METHOD,
                    }
                )

            bootstrap_start = time.perf_counter()
            ci_rows, samples, keys, point = bootstrap_intervals(
                test_engine, codes, counts, model_name, seed
            )
            all_ci.extend(ci_rows)
            model_samples.append(samples)
            model_points.append(point)
            np.savez_compressed(
                args.output_dir / "artifacts" / model_name / f"{run_id}_bootstrap_metrics.npz",
                values=samples,
                keys=np.asarray(keys),
                point=point,
            )
            elapsed = time.perf_counter() - test_start
            all_runtime.append(
                {
                    "model": model_name,
                    "run_id": run_id,
                    "seed": seed,
                    "fit_seconds": manifest["fit_seconds"],
                    "validation_prediction_seconds": manifest["validation_prediction_seconds"],
                    "fit_validation_freeze_seconds": manifest["fit_validation_freeze_seconds"],
                    "test_prediction_and_metrics_seconds": bootstrap_start - test_start,
                    "bootstrap_seconds": time.perf_counter() - bootstrap_start,
                    "total_run_seconds": manifest["fit_validation_freeze_seconds"] + elapsed,
                    "deterministic_repetition": model_name == "naive_bayes",
                }
            )
            print(
                f"{model_name} seed {seed}: test metrics and 1,000 student-cluster draws complete",
                flush=True,
            )
            del models
            gc.collect()
        assert keys is not None
        all_ci.extend(
            ci_records(
                np.mean(np.stack(model_samples), axis=0),
                np.mean(np.stack(model_points), axis=0),
                keys,
                model_name,
                "mean_of_runs",
                None,
            )
        )

    results = args.output_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_aggregate).to_csv(results / f"{CONDITION}_run_metrics.csv", **CSV_OPTIONS)
    pd.DataFrame(all_labels).to_csv(results / f"{CONDITION}_label_metrics.csv", **CSV_OPTIONS)
    pd.DataFrame(all_thresholds).to_csv(results / f"{CONDITION}_thresholds.csv", **CSV_OPTIONS)
    pd.DataFrame(all_ci).to_csv(results / f"{CONDITION}_bootstrap_ci.csv", **CSV_OPTIONS)
    pd.DataFrame(all_runtime).to_csv(results / f"{CONDITION}_runtime.csv", **CSV_OPTIONS)

    run_metrics = pd.DataFrame(all_aggregate)
    summary = (
        run_metrics.groupby(["condition", "model", "split", "metric", "averaging"], sort=False)[
            "value"
        ]
        .agg(n_runs="count", mean="mean", sd="std")
        .reset_index()
    )
    summary[
        "sd_definition"
    ] = "sample SD, ddof=1; NB repetitions are deterministic, not stochastic variability"
    summary.to_csv(results / f"{CONDITION}_summary_metrics.csv", **CSV_OPTIONS)

    configs = {}
    for model_name in MODEL_NAMES:
        manifests = []
        for seed in args.seeds:
            path = args.output_dir / "artifacts" / model_name / f"seed_{seed}_fit_manifest.json"
            manifests.append(json.loads(path.read_text(encoding="utf-8")))
        configs[model_name] = {
            "fixed_config": importlib.import_module(MODEL_MODULES[model_name]).CONFIG,
            "runs": manifests,
        }
    write_json(
        results / f"{CONDITION}_model_configs.json",
        {
            "models": configs,
            "tfidf": json.loads(
                (args.output_dir / "artifacts" / "tfidf_manifest.json").read_text()
            ),
            "protocol": json.loads(
                (args.output_dir / "artifacts" / "experiment_protocol.json").read_text()
            ),
            "test": {
                "rows": len(test),
                "students": len(groups),
                "feature_shape": list(test_matrix.shape),
                "feature_nonzero": int(test_matrix.nnz),
            },
        },
    )
    write_json(
        args.output_dir / "artifacts" / "evaluation_complete.json",
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "test_evaluated_after_all_fits_frozen": True,
            "test_used_for_configuration_or_threshold_selection": False,
            "resampling_or_augmentation": True,
            "result_sha256": {
                path.name: sha256(path) for path in sorted(results.glob(f"{CONDITION}_*"))
            },
        },
    )


def run_pipeline(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("results", "predictions", "artifacts", "logs"):
        (args.output_dir / name).mkdir(exist_ok=True)
    audit = input_audit(args)
    write_json(args.output_dir / "results" / f"{CONDITION}_validation_checks.json", audit)
    lock_protocol(args, audit)
    train, validation, train_matrix, validation_matrix = prepare_features(args, audit)
    print(
        f"Train-only TF-IDF ready: {train_matrix.shape[0]} rows x {train_matrix.shape[1]} features; "
        f"validation transformed: {validation_matrix.shape[0]} rows",
        flush=True,
    )
    fit_all_models(args, train, validation, train_matrix, validation_matrix)
    evaluate_all_models(args)


def main() -> None:
    run_pipeline(parse_args("Train and evaluate the three classical models."))


if __name__ == "__main__":
    main()
