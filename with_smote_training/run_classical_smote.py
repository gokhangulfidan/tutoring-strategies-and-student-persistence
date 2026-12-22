from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits


from mlsmote import mlsmote_resample, model_directory

MODEL_DIR = model_directory()
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import run_classical_models as original_common
import naive_bayes as original_nb
import random_forest as original_rf
import xgboost_model as original_xgb


LABELS = original_common.LABELS
MODEL_NAMES = original_common.MODEL_NAMES
MODEL_MODULES = {
    "random_forest": original_rf,
    "naive_bayes": original_nb,
    "xgboost": original_xgb,
}
CONDITION = "mlsmote"
K_NEIGHBORS = 5
RESAMPLING_PASSES = 3
CSV_OPTIONS = original_common.CSV_OPTIONS
PAIRED_METRICS = [
    ("f1", "macro"),
    ("f1", "micro"),
    ("f1", "weighted"),
    ("roc_auc", "macro"),
    ("average_precision", "macro"),
    ("pr_auc_trapezoidal", "macro"),
    ("hamming_loss", "none"),
]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def write_json(path: Path, value: object) -> None:
    original_common.write_json(path, value)


def sha256(path: Path) -> str:
    return original_common.sha256(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the three classical models with MLSMOTE."
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--original-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--k-neighbors", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260904)
    args = parser.parse_args()
    require(args.seeds == [42, 43, 44, 45, 46], "Final runs require seeds 42 43 44 45 46 in order.")
    require(args.k_neighbors == K_NEIGHBORS, "Final MLSMOTE fixes k_neighbors=5.")
    require(args.bootstrap_replicates == 1000, "Final benchmark requires 1,000 bootstrap draws.")
    require(
        args.bootstrap_seed == 20260904, "Bootstrap seed must match frozen Original seed 20260904."
    )
    require(1 <= args.jobs <= 8, "Use 1-8 CPU threads.")
    source_root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    require(
        output != source_root and source_root not in output.parents,
        "Refusing to write outputs inside the source tree.",
    )
    require(
        args.original_output.resolve() != output,
        "MLSMOTE output must not overwrite Original output.",
    )
    return args


def normalized_json(value: object) -> object:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def sparse_hash(matrix: sp.csr_matrix) -> str:
    matrix = matrix.tocsr(copy=True)
    matrix.sort_indices()
    matrix.eliminate_zeros()
    digest = hashlib.sha256()
    digest.update(
        json.dumps({"shape": matrix.shape, "dtype": str(matrix.dtype)}, sort_keys=True).encode()
    )
    digest.update(matrix.indptr.astype(np.int64).tobytes())
    digest.update(matrix.indices.astype(np.int64).tobytes())
    digest.update(matrix.data.tobytes())
    return digest.hexdigest()


def vectorizer_fingerprint(vectorizer: object) -> str:
    digest = hashlib.sha256()
    config = {key: vectorizer.get_params()[key] for key in original_common.TFIDF_CONFIG}
    digest.update(json.dumps(normalized_json(config), sort_keys=True).encode())
    for token, index in sorted(vectorizer.vocabulary_.items()):
        digest.update(token.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(index).encode())
        digest.update(b"\n")
    digest.update(np.asarray(vectorizer.idf_).tobytes())
    return digest.hexdigest()


def snapshot_trees(paths: list[Path]) -> dict[str, str]:
    snapshot = {}
    for root in paths:
        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.name == ".DS_Store"
                or "__pycache__" in path.parts
                or path.suffix == ".pyc"
            ):
                continue
            snapshot[f"{root.name}/{path.relative_to(root)}"] = sha256(path)
    return snapshot


def snapshot_digest(snapshot: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def validate_original_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, object], dict[str, str]]:
    original_output = args.original_output.resolve()
    required = [
        original_output / "results" / "original_model_configs.json",
        original_output / "artifacts" / "tfidf_vectorizer.joblib",
        original_output / "artifacts" / "bootstrap_student_draws.npz",
    ]
    for path in required:
        require(path.is_file(), f"Missing frozen Original artifact: {path}")
    configs = json.loads(required[0].read_text(encoding="utf-8"))
    for model_name, module in MODEL_MODULES.items():
        require(
            normalized_json(configs["models"][model_name]["fixed_config"])
            == normalized_json(module.CONFIG),
            f"{model_name} source config differs from frozen Original results.",
        )
    require(
        normalized_json(configs["protocol"]["features"]["tfidf"])
        == normalized_json(original_common.TFIDF_CONFIG),
        "TF-IDF config differs from frozen Original.",
    )
    require(configs["protocol"]["seeds"] == args.seeds, "Seed list differs from Original.")
    hashes = {str(path.relative_to(original_output)): sha256(path) for path in required}
    return configs, hashes


def save_predictions(
    path: Path,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    model: str,
    seed: int,
    split: str,
) -> None:
    output = pd.DataFrame(
        {
            "source_index": frame.source_index,
            "student_cluster_id": original_common.pseudonymous_cluster_ids(frame),
            "condition": CONDITION,
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "split": split,
        }
    )
    for index, label in enumerate(LABELS):
        output[f"true_{label}"] = frame[label].to_numpy()
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"pred_{label}"] = (probabilities[:, index] >= thresholds[index]).astype(int)
        output[f"threshold_{label}"] = thresholds[index]
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, **CSV_OPTIONS)


def metric_records(
    engine: original_common.MetricEngine,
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
    counts = {
        label: {
            metric: int(round(values[("label_count", label, metric, "binary")]))
            for metric in ("positive_support", "predicted_positive", "tp", "fp", "tn", "fn")
        }
        for label in LABELS
    }
    aggregate, per_label = [], []
    for (scope, label, metric, averaging), value in values.items():
        if scope == "aggregate":
            aggregate.append({**common, "metric": metric, "averaging": averaging, "value": value})
        elif scope == "label":
            per_label.append(
                {
                    **common,
                    "label": label,
                    "metric": metric,
                    "averaging": averaging,
                    "value": value,
                    **counts[label],
                }
            )
    return aggregate, per_label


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
        valid = samples[:, index][np.isfinite(samples[:, index])]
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


def bootstrap_metrics(
    engine: original_common.MetricEngine,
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
    return ci_records(samples, point, keys, model, f"seed_{seed}", seed), samples, keys, point


def copy_and_load_original_bootstrap(
    args: argparse.Namespace, test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, object]]:
    source = args.original_output / "artifacts" / "bootstrap_student_draws.npz"
    destination = args.output_dir / "artifacts" / "bootstrap_student_draws.npz"
    shutil.copyfile(source, destination)
    require(
        sha256(source) == sha256(destination),
        "Copied bootstrap plan does not exactly match Original bytes.",
    )
    plan = np.load(destination, allow_pickle=False)
    groups = plan["pseudonymous_student_groups"].tolist()
    counts = plan["cluster_multiplicities"]
    require(
        counts.shape == (args.bootstrap_replicates, len(groups)),
        "Unexpected Original bootstrap shape.",
    )
    require(int(plan["seed"]) == args.bootstrap_seed, "Bootstrap seed differs from Original.")
    clusters = original_common.pseudonymous_cluster_ids(test)
    require(
        sorted(clusters.unique()) == groups, "Test student groups differ from frozen Original plan."
    )
    codes = pd.Categorical(clusters, categories=groups).codes
    metadata = {
        "source": "frozen Original bootstrap_student_draws.npz",
        "original_sha256": sha256(source),
        "smote_copy_sha256": sha256(destination),
        "exact_byte_match": True,
        "replicates": counts.shape[0],
        "student_clusters": len(groups),
        "seed": int(plan["seed"]),
    }
    write_json(args.output_dir / "artifacts" / "bootstrap_reuse_metadata.json", metadata)
    return codes, counts, groups, metadata


def prepare_features(
    args: argparse.Namespace,
    audit: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, sp.csr_matrix, sp.csr_matrix, dict[str, object]]:
    train = original_common.read_partition(args.train, "train")
    validation = original_common.read_partition(args.validation, "validation")
    vectorizer, x_train, x_validation, _ = original_common.build_feature_matrices(
        train.response, validation.response
    )
    require(x_train.shape == (19138, 21422), f"Unexpected Train TF-IDF shape: {x_train.shape}")
    require(
        x_validation.shape == (2386, 21422),
        f"Unexpected Validation TF-IDF shape: {x_validation.shape}",
    )
    original_vectorizer = joblib.load(
        args.original_output / "artifacts" / "tfidf_vectorizer.joblib"
    )
    require(
        vectorizer.vocabulary_ == original_vectorizer.vocabulary_,
        "TF-IDF vocabulary differs from Original.",
    )
    require(
        np.array_equal(vectorizer.idf_, original_vectorizer.idf_),
        "TF-IDF IDF weights differ from Original.",
    )
    fingerprint = vectorizer_fingerprint(vectorizer)
    original_fingerprint = vectorizer_fingerprint(original_vectorizer)
    require(
        fingerprint == original_fingerprint, "Canonical TF-IDF fingerprint differs from Original."
    )
    path = args.output_dir / "artifacts" / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, path, compress=3)
    manifest = {
        "config": original_common.TFIDF_CONFIG,
        "fit_partition": "original Train only",
        "feature_count": x_train.shape[1],
        "train_shape": list(x_train.shape),
        "validation_shape": list(x_validation.shape),
        "train_sparse_hash": sparse_hash(x_train),
        "validation_sparse_hash_before_resampling": sparse_hash(x_validation),
        "canonical_fingerprint": fingerprint,
        "original_canonical_fingerprint": original_fingerprint,
        "vocabulary_exact_match": True,
        "idf_exact_match": True,
        "new_vectorizer_sha256": sha256(path),
        "original_vectorizer_sha256": sha256(
            args.original_output / "artifacts" / "tfidf_vectorizer.joblib"
        ),
        "input_sha256": audit["sha256"],
    }
    write_json(args.output_dir / "artifacts" / "tfidf_manifest.json", manifest)
    return train, validation, x_train, x_validation, manifest


def fit_all(
    args: argparse.Namespace,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    x_train: sp.csr_matrix,
    x_validation: sp.csr_matrix,
) -> tuple[
    list[dict[str, object]], list[pd.DataFrame], list[pd.DataFrame], list[dict[str, object]]
]:
    y_train = train[LABELS].to_numpy(dtype=np.int8)
    y_validation = validation[LABELS].to_numpy(dtype=np.int8)
    validation_hash = sparse_hash(x_validation)
    summaries, imbalance_frames, combination_frames, runtimes = [], [], [], []
    frozen_files = []
    for seed in args.seeds:
        resample_start = time.perf_counter()
        result = mlsmote_resample(
            x_train,
            y_train,
            LABELS,
            seed=seed,
            k_neighbors=args.k_neighbors,
            jobs=args.jobs,
            passes=RESAMPLING_PASSES,
        )
        resample_seconds = time.perf_counter() - resample_start
        require(
            sparse_hash(x_validation) == validation_hash,
            "Validation matrix changed during resampling.",
        )
        require(
            result.summary["minimum_synthetic_feature_value"] >= 0.0, "Negative synthetic features."
        )
        seed_dir = args.output_dir / "artifacts" / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        synthetic_path = seed_dir / "synthetic_features.npz"
        labels_path = seed_dir / "synthetic_labels.npy"
        provenance_path = seed_dir / "synthetic_provenance.csv"
        sp.save_npz(synthetic_path, result.x_synthetic, compressed=True)
        np.save(labels_path, result.y_synthetic, allow_pickle=False)
        result.provenance.to_csv(provenance_path, **CSV_OPTIONS)
        result.summary.update(
            {
                "resampling_seconds": resample_seconds,
                "synthetic_feature_file": str(synthetic_path.relative_to(args.output_dir)),
                "synthetic_feature_sha256": sha256(synthetic_path),
                "synthetic_label_file": str(labels_path.relative_to(args.output_dir)),
                "synthetic_label_sha256": sha256(labels_path),
                "provenance_file": str(provenance_path.relative_to(args.output_dir)),
                "provenance_sha256": sha256(provenance_path),
                "original_train_sparse_hash_after_resampling": sparse_hash(x_train),
                "validation_sparse_hash_after_resampling": sparse_hash(x_validation),
            }
        )
        summaries.append(result.summary)
        imbalance_frames.append(result.imbalance)
        combination_frames.append(result.combination_counts)
        runtimes.append(
            {
                "stage": "mlsmote_resampling",
                "model": "shared",
                "run_id": f"seed_{seed}",
                "seed": seed,
                "seconds": resample_seconds,
                "shared_across_models": True,
            }
        )

        for model_name in MODEL_NAMES:
            module = MODEL_MODULES[model_name]
            start = time.perf_counter()
            print(
                f"{model_name} seed {seed}: fitting on {result.x_resampled.shape[0]} MLSMOTE Train rows",
                flush=True,
            )
            models, notes = original_common.train_binary_models(
                module,
                seed,
                args.jobs,
                result.x_resampled,
                result.y_resampled,
                x_validation,
                y_validation,
            )
            fit_seconds = time.perf_counter() - start
            prediction_start = time.perf_counter()
            probabilities = original_common.positive_probabilities(models, x_validation)
            thresholds = original_common.select_thresholds(y_validation, probabilities)
            validation_seconds = time.perf_counter() - prediction_start
            model_dir = args.output_dir / "artifacts" / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / f"seed_{seed}.joblib"
            joblib.dump(models, model_path, compress=3)
            prediction_path = (
                args.output_dir / "predictions" / f"{model_name}_seed_{seed}_validation.csv"
            )
            save_predictions(
                prediction_path,
                validation,
                probabilities,
                thresholds,
                model_name,
                seed,
                "validation",
            )
            freeze_seconds = time.perf_counter() - start
            manifest_path = model_dir / f"seed_{seed}_fit_manifest.json"
            write_json(
                manifest_path,
                {
                    "model": model_name,
                    "run_id": f"seed_{seed}",
                    "seed": seed,
                    "mlsmote_seed": seed,
                    "fixed_original_config": module.CONFIG,
                    "resampling_summary": result.summary,
                    "thresholds": dict(zip(LABELS, thresholds.tolist())),
                    "threshold_method": original_common.THRESHOLD_METHOD,
                    "threshold_selection_partition": "untouched validation",
                    "classifiers": original_common.safe_model_details(models),
                    "warnings": notes,
                    "fit_seconds": fit_seconds,
                    "validation_prediction_seconds": validation_seconds,
                    "fit_validation_freeze_seconds": freeze_seconds,
                    "model_file": str(model_path.relative_to(args.output_dir)),
                    "model_sha256": sha256(model_path),
                    "validation_predictions": str(prediction_path.relative_to(args.output_dir)),
                    "validation_predictions_sha256": sha256(prediction_path),
                },
            )
            frozen_files.extend([model_path, prediction_path, manifest_path])
            runtimes.append(
                {
                    "stage": "fit_validation_freeze",
                    "model": model_name,
                    "run_id": f"seed_{seed}",
                    "seed": seed,
                    "seconds": freeze_seconds,
                    "shared_across_models": False,
                }
            )
            print(f"{model_name} seed {seed}: validation thresholds frozen", flush=True)
            del models
            gc.collect()
        del result
        gc.collect()
    write_json(
        args.output_dir / "artifacts" / "all_fits_frozen_before_test.json",
        {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": list(MODEL_NAMES),
            "seeds": args.seeds,
            "run_count": len(MODEL_NAMES) * len(args.seeds),
            "thresholds_frozen_on_untouched_validation": True,
            "test_used_for_model_or_resampling_selection": False,
            "artifact_sha256": {
                str(path.relative_to(args.output_dir)): sha256(path) for path in frozen_files
            },
        },
    )
    return summaries, imbalance_frames, combination_frames, runtimes


def evaluate_all(
    args: argparse.Namespace,
    x_validation_hash: str,
    runtimes: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    frozen_path = args.output_dir / "artifacts" / "all_fits_frozen_before_test.json"
    require(frozen_path.exists(), "All MLSMOTE fits must be frozen before Test evaluation.")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for relative, expected in frozen["artifact_sha256"].items():
        require(
            sha256(args.output_dir / relative) == expected,
            f"Frozen MLSMOTE artifact changed: {relative}",
        )

    test = original_common.read_partition(args.test, "test")
    validation = original_common.read_partition(args.validation, "validation")
    vectorizer = joblib.load(args.output_dir / "artifacts" / "tfidf_vectorizer.joblib")
    x_validation = vectorizer.transform(validation.response).tocsr()
    x_test = vectorizer.transform(test.response).tocsr()
    require(
        sparse_hash(x_validation) == x_validation_hash,
        "Untouched Validation representation changed.",
    )
    original_vectorizer = joblib.load(
        args.original_output / "artifacts" / "tfidf_vectorizer.joblib"
    )
    original_x_test = original_vectorizer.transform(test.response).tocsr()
    require(
        sparse_hash(x_test) == sparse_hash(original_x_test),
        "Test representation differs from Original.",
    )
    y_test = test[LABELS].to_numpy(dtype=np.int8)
    codes, counts, groups, bootstrap_metadata = copy_and_load_original_bootstrap(args, test)

    all_aggregate, all_labels, all_thresholds, all_ci = [], [], [], []
    per_model_samples: dict[str, list[np.ndarray]] = {name: [] for name in MODEL_NAMES}
    per_model_points: dict[str, list[np.ndarray]] = {name: [] for name in MODEL_NAMES}
    keys: list[tuple[str, str, str, str]] | None = None
    for model_name in MODEL_NAMES:
        for seed in args.seeds:
            manifest_path = (
                args.output_dir / "artifacts" / model_name / f"seed_{seed}_fit_manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model_path = args.output_dir / manifest["model_file"]
            require(sha256(model_path) == manifest["model_sha256"], "MLSMOTE model hash mismatch.")
            models = joblib.load(model_path)
            thresholds = np.asarray([manifest["thresholds"][label] for label in LABELS])
            start = time.perf_counter()
            with threadpool_limits(limits=args.jobs):
                probabilities = original_common.positive_probabilities(models, x_test)
            prediction_path = args.output_dir / "predictions" / f"{model_name}_seed_{seed}_test.csv"
            save_predictions(
                prediction_path, test, probabilities, thresholds, model_name, seed, "test"
            )
            engine = original_common.MetricEngine(y_test, probabilities, thresholds)
            aggregate, per_label = metric_records(engine, model_name, seed, "test")
            all_aggregate.extend(aggregate)
            all_labels.extend(per_label)

            validation_predictions = pd.read_csv(
                args.output_dir / manifest["validation_predictions"], float_precision="round_trip"
            )
            y_validation = validation_predictions[[f"true_{label}" for label in LABELS]].to_numpy(
                dtype=np.int8
            )
            p_validation = validation_predictions[[f"prob_{label}" for label in LABELS]].to_numpy()
            aggregate, per_label = metric_records(
                original_common.MetricEngine(y_validation, p_validation, thresholds),
                model_name,
                seed,
                "validation",
            )
            all_aggregate.extend(aggregate)
            all_labels.extend(per_label)
            for label in LABELS:
                all_thresholds.append(
                    {
                        "condition": CONDITION,
                        "model": model_name,
                        "run_id": f"seed_{seed}",
                        "seed": seed,
                        "label": label,
                        "threshold": manifest["thresholds"][label],
                        "selection_partition": "untouched validation",
                        "method": original_common.THRESHOLD_METHOD,
                    }
                )
            bootstrap_start = time.perf_counter()
            ci_rows, samples, keys, point = bootstrap_metrics(
                engine, codes, counts, model_name, seed
            )
            all_ci.extend(ci_rows)
            per_model_samples[model_name].append(samples)
            per_model_points[model_name].append(point)
            np.savez_compressed(
                args.output_dir / "artifacts" / model_name / f"seed_{seed}_bootstrap_metrics.npz",
                values=samples,
                keys=np.asarray(keys),
                point=point,
            )
            runtimes.append(
                {
                    "stage": "test_evaluation_and_bootstrap",
                    "model": model_name,
                    "run_id": f"seed_{seed}",
                    "seed": seed,
                    "seconds": time.perf_counter() - start,
                    "test_prediction_metrics_seconds": bootstrap_start - start,
                    "bootstrap_seconds": time.perf_counter() - bootstrap_start,
                    "shared_across_models": False,
                }
            )
            print(
                f"{model_name} seed {seed}: Test and shared student bootstrap complete", flush=True
            )
            del models
            gc.collect()
        assert keys is not None
        all_ci.extend(
            ci_records(
                np.mean(np.stack(per_model_samples[model_name]), axis=0),
                np.mean(np.stack(per_model_points[model_name]), axis=0),
                keys,
                model_name,
                "mean_of_runs",
                None,
            )
        )

    results = args.output_dir / "results"
    pd.DataFrame(all_aggregate).to_csv(results / "smote_run_metrics.csv", **CSV_OPTIONS)
    pd.DataFrame(all_labels).to_csv(results / "smote_label_metrics.csv", **CSV_OPTIONS)
    pd.DataFrame(all_thresholds).to_csv(results / "smote_thresholds.csv", **CSV_OPTIONS)
    pd.DataFrame(all_ci).to_csv(results / "smote_bootstrap_ci.csv", **CSV_OPTIONS)
    run = pd.DataFrame(all_aggregate)
    summary = (
        run.groupby(["condition", "model", "split", "metric", "averaging"], sort=False)["value"]
        .agg(n_runs="count", mean="mean", sd="std")
        .reset_index()
    )
    summary["sd_definition"] = "sample SD, ddof=1, across MLSMOTE/model seeds 42-46"
    summary.to_csv(results / "smote_summary_metrics.csv", **CSV_OPTIONS)
    return runtimes, {
        "test_rows": len(test),
        "test_students": len(groups),
        "validation_sparse_hash_after_all_resampling": sparse_hash(x_validation),
        "test_sparse_hash": sparse_hash(x_test),
        "test_exact_match_to_original_representation": True,
        "bootstrap": bootstrap_metadata,
    }


def paired_vs_original(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for model_name in MODEL_NAMES:
        run_differences: dict[tuple[str, str], list[np.ndarray]] = {
            key: [] for key in PAIRED_METRICS
        }
        run_points: dict[tuple[str, str], list[tuple[float, float]]] = {
            key: [] for key in PAIRED_METRICS
        }
        for seed in args.seeds:
            smote = np.load(
                args.output_dir / "artifacts" / model_name / f"seed_{seed}_bootstrap_metrics.npz",
                allow_pickle=False,
            )
            original = np.load(
                args.original_output
                / "artifacts"
                / model_name
                / f"seed_{seed}_bootstrap_metrics.npz",
                allow_pickle=False,
            )
            require(
                np.array_equal(smote["keys"], original["keys"]),
                "Bootstrap metric key order differs from Original.",
            )
            keys = [tuple(row) for row in smote["keys"].tolist()]
            for metric, averaging in PAIRED_METRICS:
                key = ("aggregate", "all", metric, averaging)
                index = keys.index(key)
                difference = smote["values"][:, index] - original["values"][:, index]
                point_difference = float(smote["point"][index] - original["point"][index])
                lower, upper = np.quantile(difference[np.isfinite(difference)], [0.025, 0.975])
                direction = (
                    "negative is favorable" if metric == "hamming_loss" else "positive is favorable"
                )
                rows.append(
                    {
                        "model": model_name,
                        "run_id": f"seed_{seed}",
                        "seed": seed,
                        "metric": metric,
                        "averaging": averaging,
                        "smote_estimate": float(smote["point"][index]),
                        "original_estimate": float(original["point"][index]),
                        "difference_smote_minus_original": point_difference,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "confidence": 0.95,
                        "paired_bootstrap_replicates": len(difference),
                        "direction": direction,
                        "ci_includes_zero": bool(lower <= 0 <= upper),
                        "interpretation": "not clearly separated from zero"
                        if lower <= 0 <= upper
                        else "CI excludes zero",
                    }
                )
                run_differences[(metric, averaging)].append(difference)
                run_points[(metric, averaging)].append(
                    (float(smote["point"][index]), float(original["point"][index]))
                )
        for metric, averaging in PAIRED_METRICS:
            difference = np.mean(np.stack(run_differences[(metric, averaging)]), axis=0)
            smote_point = float(np.mean([item[0] for item in run_points[(metric, averaging)]]))
            original_point = float(np.mean([item[1] for item in run_points[(metric, averaging)]]))
            lower, upper = np.quantile(difference[np.isfinite(difference)], [0.025, 0.975])
            rows.append(
                {
                    "model": model_name,
                    "run_id": "mean_of_runs",
                    "seed": None,
                    "metric": metric,
                    "averaging": averaging,
                    "smote_estimate": smote_point,
                    "original_estimate": original_point,
                    "difference_smote_minus_original": smote_point - original_point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence": 0.95,
                    "paired_bootstrap_replicates": len(difference),
                    "direction": "negative is favorable"
                    if metric == "hamming_loss"
                    else "positive is favorable",
                    "ci_includes_zero": bool(lower <= 0 <= upper),
                    "interpretation": "not clearly separated from zero"
                    if lower <= 0 <= upper
                    else "CI excludes zero",
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "results" / "smote_paired_vs_original.csv", **CSV_OPTIONS)
    return result


def run_pipeline(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("results", "predictions", "artifacts", "logs"):
        (args.output_dir / name).mkdir(exist_ok=True)
    original_roots = [MODEL_DIR, args.original_output.resolve()]
    before_snapshot = snapshot_trees(original_roots)
    original_configs, original_artifact_hashes = validate_original_protocol(args)
    input_audit = original_common.input_audit(args)
    train, validation, x_train, x_validation, feature_manifest = prepare_features(args, input_audit)
    protocol = {
        "version": "final_chronological_mlsmote",
        "condition": CONDITION,
        "input": input_audit,
        "labels": LABELS,
        "features": feature_manifest,
        "mlsmote": {
            "k_neighbors": args.k_neighbors,
            "passes": RESAMPLING_PASSES,
            "minority_definition": "IRLbl > current MeanIR (recomputed each pass)",
            "resampling_amount": (
                f"{RESAMPLING_PASSES} iterative passes; recompute IRLbl > MeanIR after each pass; "
                "one synthetic sample per original seed in each active minority-label bag"
            ),
            "neighbor_space": "Euclidean distance in original-Train-fitted sparse TF-IDF",
            "feature_rule": "seed + gap*(reference-seed), reference uniformly sampled among 5 nearest distinct neighbors",
            "label_rule": "ranking strict majority across seed plus 5 neighbors; at least 4 of 6",
        },
        "fixed_original_configs": {name: module.CONFIG for name, module in MODEL_MODULES.items()},
        "seeds": args.seeds,
        "threshold_method": original_common.THRESHOLD_METHOD,
        "bootstrap_source": "frozen Original draws",
        "original_artifact_hashes": original_artifact_hashes,
        "smote_code_sha256": {
            path.name: sha256(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }
    write_json(args.output_dir / "artifacts" / "experiment_protocol.json", protocol)
    summaries, imbalance_frames, combination_frames, runtimes = fit_all(
        args, train, validation, x_train, x_validation
    )
    results = args.output_dir / "results"
    pd.DataFrame(summaries).to_csv(results / "smote_resampling_summary.csv", **CSV_OPTIONS)
    pd.concat(imbalance_frames, ignore_index=True).to_csv(
        results / "smote_label_imbalance.csv", **CSV_OPTIONS
    )
    pd.concat(combination_frames, ignore_index=True).to_csv(
        results / "smote_label_combinations.csv", **CSV_OPTIONS
    )
    runtimes, evaluation_checks = evaluate_all(
        args, feature_manifest["validation_sparse_hash_before_resampling"], runtimes
    )
    paired_vs_original(args)
    pd.DataFrame(runtimes).to_csv(results / "smote_runtime.csv", **CSV_OPTIONS)

    model_configs = {}
    for model_name in MODEL_NAMES:
        manifests = []
        for seed in args.seeds:
            path = args.output_dir / "artifacts" / model_name / f"seed_{seed}_fit_manifest.json"
            manifests.append(json.loads(path.read_text(encoding="utf-8")))
        model_configs[model_name] = {
            "fixed_config": MODEL_MODULES[model_name].CONFIG,
            "runs": manifests,
        }
    write_json(
        results / "smote_model_configs.json",
        {
            "protocol": protocol,
            "models": model_configs,
            "original_protocol": original_configs["protocol"],
        },
    )
    after_snapshot = snapshot_trees(original_roots)
    require(
        before_snapshot == after_snapshot,
        "A frozen Original file changed during MLSMOTE execution.",
    )
    validation_checks = {
        "status": "passed",
        "input": input_audit,
        "original_snapshot_before_digest": snapshot_digest(before_snapshot),
        "original_snapshot_after_digest": snapshot_digest(after_snapshot),
        "original_files_unchanged": True,
        "original_file_count_checked": len(before_snapshot),
        "original_configs_exact_match": True,
        "tfidf_vocabulary_exact_match": True,
        "tfidf_idf_exact_match": True,
        "tfidf_canonical_fingerprint_match": True,
        "tfidf_feature_count": x_train.shape[1],
        "validation_test_resampled": False,
        "complete_training_matrix_densified": False,
        "all_synthetic_features_nonnegative": all(
            item["minimum_synthetic_feature_value"] >= 0 for item in summaries
        ),
        "all_synthetic_labels_binary": True,
        "all_synthetic_rows_interpolated_not_duplicated": all(
            item["synthetic_rows_matching_original"] == 0 and item["duplicate_synthetic_rows"] == 0
            for item in summaries
        ),
        "shared_bootstrap_exact_match": evaluation_checks["bootstrap"]["exact_byte_match"],
        "evaluation": evaluation_checks,
    }
    write_json(results / "smote_validation_checks.json", validation_checks)
    write_json(
        args.output_dir / "artifacts" / "evaluation_complete.json",
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "all_fits_frozen_before_test": True,
            "test_used_for_selection": False,
            "original_files_unchanged": True,
            "result_sha256": {
                path.name: sha256(path) for path in sorted(results.glob("*")) if path.is_file()
            },
        },
    )


def main() -> None:
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
