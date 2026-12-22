from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


from mlsmote import model_directory

MODEL_DIR = model_directory()
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import common_transformer as original


LABELS = original.LABELS
SEEDS = original.SEEDS
HEAD_CONFIG = original.HEAD_CONFIG
POOLING_RULE = original.POOLING_RULE
THRESHOLD_RULE = original.THRESHOLD_RULE
EXPECTED_ROWS = original.EXPECTED_ROWS
K_NEIGHBORS = 5
RESAMPLING_PASSES = 3
PAIRED_METRICS = [
    ("f1", "macro"),
    ("f1", "micro"),
    ("f1", "weighted"),
    ("roc_auc", "macro"),
    ("average_precision", "macro"),
    ("pr_auc_trapezoidal", "macro"),
    ("hamming_loss", "none"),
]


@dataclass
class DenseMLSMOTEResult:
    x_resampled: np.ndarray
    y_resampled: np.ndarray
    x_synthetic: np.ndarray
    y_synthetic: np.ndarray
    provenance: pd.DataFrame
    imbalance: pd.DataFrame
    summary: dict[str, Any]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalized_json(value: object) -> object:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps({"shape": array.shape, "dtype": str(array.dtype)}, sort_keys=True).encode()
    )
    view = np.asarray(array)
    for start in range(0, len(view), 2048):
        digest.update(np.ascontiguousarray(view[start : start + 2048]).tobytes())
    return digest.hexdigest()


def finite_in_chunks(array: np.ndarray) -> bool:
    return all(
        np.isfinite(array[start : start + 2048]).all() for start in range(0, len(array), 2048)
    )


def file_state(paths: list[Path]) -> dict[str, tuple[int, int]]:
    return {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}


def imbalance_statistics(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    y = np.asarray(y)
    require(y.ndim == 2 and y.shape[1] == len(LABELS), "unexpected label matrix shape")
    require(np.isin(y, [0, 1]).all(), "labels must be binary")
    counts = y.sum(axis=0).astype(int)
    require((counts > 0).all(), "every label needs positive examples")
    irlbl = counts.max() / counts
    mean_ir = float(irlbl.mean())
    return counts, irlbl, mean_ir, irlbl > mean_ir


def strict_gap(rng: np.random.Generator) -> float:
    epsilon = np.finfo(np.float64).eps
    return float(epsilon + (1.0 - 2.0 * epsilon) * rng.random())


def row_hash(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row, dtype=np.float32).tobytes()).hexdigest()


def unique_interpolation(
    seed_row: np.ndarray,
    reference_row: np.ndarray,
    rng: np.random.Generator,
    forbidden_hashes: set[str],
    max_attempts: int = 256,
) -> tuple[np.ndarray, float, str, int]:
    for attempt in range(1, max_attempts + 1):
        gap = strict_gap(rng)
        candidate = (
            seed_row.astype(np.float64)
            + gap * (reference_row.astype(np.float64) - seed_row.astype(np.float64))
        ).astype(np.float32)
        candidate_hash = row_hash(candidate)
        if (
            not np.array_equal(candidate, seed_row)
            and not np.array_equal(candidate, reference_row)
            and candidate_hash not in forbidden_hashes
        ):
            return candidate, gap, candidate_hash, attempt
    raise ValueError("failed to generate a unique genuine interpolation after 256 strict-gap draws")


def nearest_distinct_neighbors(
    bag: np.ndarray,
    global_indices: np.ndarray,
    k_neighbors: int,
    jobs: int,
) -> list[np.ndarray]:
    require(len(global_indices) > k_neighbors, "minority-label bag is too small for k=5")
    search = NearestNeighbors(metric="euclidean", algorithm="brute", n_jobs=jobs)
    search.fit(bag)
    result: list[np.ndarray | None] = [None] * len(global_indices)
    pending = np.arange(len(global_indices), dtype=int)
    requested = min(len(global_indices), max(k_neighbors + 1, 16))
    while len(pending):
        distances, local_neighbors = search.kneighbors(bag[pending], n_neighbors=requested)
        unresolved = []
        for row_position, local_seed in enumerate(pending):
            candidates = []
            for distance, local_neighbor in zip(
                distances[row_position], local_neighbors[row_position]
            ):
                local_neighbor = int(local_neighbor)

                if (
                    local_neighbor == int(local_seed)
                    or float(distance) <= 0.0
                    or np.array_equal(bag[local_neighbor], bag[int(local_seed)])
                ):
                    continue
                candidates.append((float(distance), int(global_indices[local_neighbor])))
            candidates.sort(key=lambda item: (item[0], item[1]))

            boundary_complete = requested == len(global_indices) or (
                len(candidates) >= k_neighbors
                and candidates[k_neighbors - 1][0] < float(distances[row_position, -1])
            )
            if len(candidates) >= k_neighbors and boundary_complete:
                result[int(local_seed)] = np.asarray(
                    [item[1] for item in candidates[:k_neighbors]], dtype=int
                )
            else:
                unresolved.append(int(local_seed))
        if not unresolved:
            break
        require(
            requested < len(global_indices), "fewer than five distinct positive-distance neighbors"
        )
        pending = np.asarray(unresolved, dtype=int)
        requested = min(len(global_indices), requested * 2)
    require(all(item is not None for item in result), "nearest-neighbor resolution failed")
    return [item for item in result if item is not None]


def dense_mlsmote(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    k_neighbors: int = 5,
    jobs: int = 1,
    passes: int = RESAMPLING_PASSES,
) -> DenseMLSMOTEResult:
    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train, dtype=np.int8)
    require(x_train.ndim == 2 and x_train.shape[0] == len(y_train), "feature/label row mismatch")
    require(x_train.dtype == np.float32, "frozen contextual embeddings must be float32")
    require(finite_in_chunks(x_train), "non-finite original embeddings")
    require(k_neighbors == 5, "final benchmark fixes k_neighbors=5")
    require(passes >= 1, "MLSMOTE requires at least one pass")
    counts_before, ir_before, mean_ir_before, minority = imbalance_statistics(y_train)
    rng = np.random.default_rng(seed)
    synthetic_rows: list[np.ndarray] = []
    synthetic_labels: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    original_hashes = {row_hash(row) for row in x_train}
    forbidden_hashes = set(original_hashes)
    collision_retries = 0
    y_current = y_train
    selected_ever = np.zeros(len(LABELS), dtype=bool)
    bag_indices_cache: dict[int, np.ndarray] = {}
    neighbors_cache: dict[int, list[np.ndarray]] = {}
    active_labels_by_pass: list[dict[str, Any]] = []
    for pass_index in range(1, passes + 1):
        _, _, pass_mean_ir, pass_minority = imbalance_statistics(y_current)
        pass_active_labels = [LABELS[index] for index in np.flatnonzero(pass_minority)]
        pass_new_labels: list[np.ndarray] = []
        for label_index, label in enumerate(LABELS):
            if not pass_minority[label_index]:
                continue
            selected_ever[label_index] = True
            if label_index not in bag_indices_cache:
                bag_indices = np.flatnonzero(y_train[:, label_index] == 1)
                bag_indices_cache[label_index] = bag_indices
                neighbors_cache[label_index] = nearest_distinct_neighbors(
                    x_train[bag_indices], bag_indices, k_neighbors, jobs
                )
            bag_indices = bag_indices_cache[label_index]
            neighbors_by_seed = neighbors_cache[label_index]
            for local_seed, global_seed in enumerate(bag_indices):
                neighbors = neighbors_by_seed[local_seed]
                reference = int(neighbors[int(rng.integers(0, k_neighbors))])
                generated, gap, generated_hash, attempts = unique_interpolation(
                    x_train[int(global_seed)], x_train[reference], rng, forbidden_hashes
                )
                forbidden_hashes.add(generated_hash)
                collision_retries += attempts - 1
                neighborhood_labels = np.vstack([y_train[int(global_seed)], y_train[neighbors]])
                synthetic_label = (neighborhood_labels.sum(axis=0) > 3).astype(np.int8)
                require(
                    synthetic_label[label_index] == 1,
                    "synthetic row lost its processed minority label",
                )
                synthetic_rows.append(generated)
                synthetic_labels.append(synthetic_label)
                pass_new_labels.append(synthetic_label)
                provenance.append(
                    {
                        "synthetic_index": len(synthetic_rows) - 1,
                        "mlsmote_seed": seed,
                        "pass_index": pass_index,
                        "minority_label": label,
                        "seed_train_row_position": int(global_seed),
                        "reference_train_row_position": reference,
                        "neighbor_train_row_positions": " ".join(map(str, neighbors.tolist())),
                        "interpolation_gap": gap,
                        "interpolation_attempts": attempts,
                        "synthetic_label_combination": "".join(map(str, synthetic_label.tolist())),
                    }
                )
        active_labels_by_pass.append(
            {
                "pass": pass_index,
                "mean_ir_before_pass": pass_mean_ir,
                "active_minority_labels": pass_active_labels,
                "synthetic_rows_added": len(pass_new_labels),
            }
        )
        if pass_new_labels:
            y_current = np.concatenate(
                [y_current, np.stack(pass_new_labels).astype(np.int8, copy=False)], axis=0
            )
        else:
            break
    require(synthetic_rows, "no minority labels met IRLbl > MeanIR")
    x_synthetic = np.stack(synthetic_rows).astype(np.float32, copy=False)
    y_synthetic = np.stack(synthetic_labels).astype(np.int8, copy=False)
    require(finite_in_chunks(x_synthetic), "non-finite synthetic embeddings")
    require(np.isin(y_synthetic, [0, 1]).all(), "synthetic labels are not binary")
    synthetic_hashes = [row_hash(row) for row in x_synthetic]
    matches_original = sum(value in original_hashes for value in synthetic_hashes)
    duplicate_synthetic = len(synthetic_hashes) - len(set(synthetic_hashes))
    require(matches_original == 0, "synthetic embedding duplicated an original Train embedding")
    require(duplicate_synthetic == 0, "duplicate synthetic embeddings generated")
    x_resampled = np.concatenate([x_train, x_synthetic], axis=0)
    y_resampled = np.concatenate([y_train, y_synthetic], axis=0)
    counts_after, ir_after, mean_ir_after, minority_after = imbalance_statistics(y_resampled)
    imbalance_rows = []
    for stage, counts, irlbl, mean_ir, current_minority in (
        ("before", counts_before, ir_before, mean_ir_before, minority),
        ("after", counts_after, ir_after, mean_ir_after, minority_after),
    ):
        for index, label in enumerate(LABELS):
            imbalance_rows.append(
                {
                    "seed": seed,
                    "stage": stage,
                    "label": label,
                    "positive_count": int(counts[index]),
                    "max_positive_count": int(counts.max()),
                    "irlbl": float(irlbl[index]),
                    "mean_ir": mean_ir,
                    "minority_irlbl_gt_meanir": bool(current_minority[index]),
                    "selected_for_resampling": bool(selected_ever[index]),
                }
            )
    summary = {
        "seed": seed,
        "k_neighbors": 5,
        "passes": passes,
        "distance": "Euclidean in frozen task-adapted contextual embedding space",
        "minority_definition": "IRLbl > current MeanIR (recomputed each pass)",
        "initial_minority_labels": [LABELS[index] for index in np.flatnonzero(minority)],
        "minority_labels": [LABELS[index] for index in np.flatnonzero(selected_ever)],
        "minority_labels_by_pass": active_labels_by_pass,
        "resampling_rule": (
            f"{passes} iterative passes; recompute IRLbl > MeanIR after each pass; "
            "one synthetic instance per original seed occurrence in each active minority-label bag"
        ),
        "label_rule": "strict majority over seed plus five neighbors; at least 4 of 6",
        "original_train_rows": int(len(x_train)),
        "synthetic_rows": int(len(x_synthetic)),
        "resampled_train_rows": int(len(x_resampled)),
        "embedding_dimension": int(x_train.shape[1]),
        "synthetic_rows_matching_original": matches_original,
        "duplicate_synthetic_rows": duplicate_synthetic,
        "unique_interpolation_retry_count": collision_retries,
        "unique_interpolation_max_attempts": 256,
        "all_synthetic_embeddings_finite": True,
        "cardinality_before": float(y_train.sum(axis=1).mean()),
        "cardinality_after": float(y_resampled.sum(axis=1).mean()),
    }
    return DenseMLSMOTEResult(
        x_resampled=x_resampled,
        y_resampled=y_resampled,
        x_synthetic=x_synthetic,
        y_synthetic=y_synthetic,
        provenance=pd.DataFrame(provenance),
        imbalance=pd.DataFrame(imbalance_rows),
        summary=summary,
    )


def required_original_paths(original_output: Path, model: str, seed: int) -> list[Path]:
    seed_dir = original_output / "artifacts" / f"seed_{seed}"
    paths = [
        seed_dir / "SEED_COMPLETE.json",
        seed_dir / "seed_manifest.json",
        seed_dir / "representation_manifest.json",
        seed_dir / "bootstrap_samples.npy",
        seed_dir / "bootstrap_metric_keys.json",
    ]
    for split in ("train", "validation", "test"):
        paths.extend(
            [
                seed_dir / f"{split}_embeddings.npy",
                seed_dir / f"{split}_labels.npy",
                seed_dir / f"{split}_source_mapping.csv",
            ]
        )
    paths.extend(
        [
            original_output
            / "predictions"
            / f"seed_{seed}"
            / f"{model}_seed_{seed}_validation.csv",
            original_output / "predictions" / f"seed_{seed}" / f"{model}_seed_{seed}_test.csv",
        ]
    )
    return paths


def validate_original_seed(
    original_output: Path, spec: dict[str, str], seed: int
) -> dict[str, Any]:
    model = spec["name"]
    seed_dir = original_output / "artifacts" / f"seed_{seed}"
    require(
        original.seed_is_complete(seed_dir, model, seed),
        f"Original {model} seed {seed} is not complete",
    )
    paths = required_original_paths(original_output, model, seed)
    for path in paths:
        require(path.exists(), f"missing Original artifact: {path}")
    seed_manifest = json.loads((seed_dir / "seed_manifest.json").read_text(encoding="utf-8"))
    representation = json.loads(
        (seed_dir / "representation_manifest.json").read_text(encoding="utf-8")
    )
    require(
        seed_manifest["model"] == model and seed_manifest["model_id"] == spec["model_id"],
        "Original model mismatch",
    )
    require(seed_manifest["seed"] == seed, "Original seed mismatch")
    require(
        normalized_json(seed_manifest["head_config"]) == normalized_json(HEAD_CONFIG),
        "Original head config mismatch",
    )
    require(representation["labels_in_order"] == LABELS, "Original label order mismatch")
    require(representation["pooling_rule"] == POOLING_RULE, "Original pooling rule mismatch")
    embeddings, labels, mappings = {}, {}, {}
    dimension = None
    artifact_hashes = {}
    for split, expected in EXPECTED_ROWS.items():
        embedding_path = seed_dir / f"{split}_embeddings.npy"
        label_path = seed_dir / f"{split}_labels.npy"
        mapping_path = seed_dir / f"{split}_source_mapping.csv"
        embeddings[split] = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
        labels[split] = np.load(label_path, allow_pickle=False)
        mappings[split] = pd.read_csv(mapping_path, dtype=str, keep_default_na=False)
        require(
            embeddings[split].shape[0] == expected and embeddings[split].ndim == 2,
            f"{split} embedding shape mismatch",
        )
        require(
            embeddings[split].dtype == np.float32 and finite_in_chunks(embeddings[split]),
            f"invalid {split} embeddings",
        )
        dimension = embeddings[split].shape[1] if dimension is None else dimension
        require(
            embeddings[split].shape[1] == dimension, "embedding dimensions differ across splits"
        )
        require(
            labels[split].shape == (expected, 5) and np.isin(labels[split], [0, 1]).all(),
            f"invalid {split} labels",
        )
        require(len(mappings[split]) == expected, f"{split} source mapping row mismatch")
        require(
            {"source_index", "student_cluster_id", "split"}.issubset(mappings[split].columns),
            f"invalid {split} mapping",
        )
        require(
            mappings[split].source_index.is_unique
            and mappings[split].source_index.str.strip().ne("").all(),
            f"invalid {split} source IDs",
        )
        require(
            mappings[split].student_cluster_id.str.strip().ne("").all(),
            f"invalid {split} student groups",
        )
        require(mappings[split].split.eq(split).all(), f"{split} mapping split mismatch")
        artifact_hashes[f"{split}_embeddings.npy"] = original.sha256(embedding_path)
        artifact_hashes[f"{split}_labels.npy"] = original.sha256(label_path)
        artifact_hashes[f"{split}_source_mapping.csv"] = original.sha256(mapping_path)
        if split in ("validation", "test"):
            prediction = pd.read_csv(
                original_output
                / "predictions"
                / f"seed_{seed}"
                / f"{model}_seed_{seed}_{split}.csv",
                dtype={"source_index": str, "student_cluster_id": str},
            )
            require(
                prediction.source_index.astype(str).tolist()
                == mappings[split].source_index.tolist(),
                f"{split} prediction/source mapping mismatch",
            )
            require(
                prediction.student_cluster_id.astype(str).tolist()
                == mappings[split].student_cluster_id.tolist(),
                f"{split} prediction/student grouping mismatch",
            )
            for index, label in enumerate(LABELS):
                require(
                    np.array_equal(
                        prediction[f"true_{label}"].to_numpy(dtype=np.int8), labels[split][:, index]
                    ),
                    f"{split} prediction/label mismatch for {label}",
                )
    require(
        int(dimension) == int(seed_manifest["hidden_dimension"]),
        "manifest hidden dimension mismatch",
    )
    require(
        "checkpoint_tree_sha256" in seed_manifest["selected_encoder"],
        "missing encoder checkpoint hash",
    )
    return {
        "seed_dir": seed_dir,
        "embeddings": embeddings,
        "labels": labels,
        "mappings": mappings,
        "dimension": int(dimension),
        "seed_manifest": seed_manifest,
        "representation_manifest": representation,
        "artifact_hashes": artifact_hashes,
        "protected_file_state": file_state(paths),
    }


def validate_model_original(original_output: Path, spec: dict[str, str]) -> None:
    marker = original_output / f"{spec['name'].upper()}_ORIGINAL_COMPLETE.json"
    require(marker.is_file(), f"missing Original completion marker: {marker}")
    value = json.loads(marker.read_text(encoding="utf-8"))
    require(
        value.get("status") == "complete" and value.get("model") == spec["name"],
        "invalid Original completion marker",
    )
    reference_labels = None
    reference_sources = None
    for seed in SEEDS:
        artifacts = validate_original_seed(original_output, spec, seed)
        current_labels = artifacts["labels"]["train"]
        current_sources = artifacts["mappings"]["train"].source_index.to_numpy()
        if reference_labels is None:
            reference_labels = current_labels.copy()
            reference_sources = current_sources.copy()
        else:
            require(
                np.array_equal(current_labels, reference_labels),
                "Train labels differ across Original seeds",
            )
            require(
                np.array_equal(current_sources, reference_sources),
                "Train row order differs across Original seeds",
            )


def validate_bootstrap(
    path: Path,
    original_artifacts: dict[str, Any],
    spec: dict[str, str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    require(path.is_file(), f"shared Original bootstrap plan is missing: {path}")
    with np.load(path, allow_pickle=False) as plan:
        groups = plan["pseudonymous_student_groups"].astype(str)
        counts = plan["cluster_multiplicities"]
        bootstrap_seed = int(plan["seed"])
    require(bootstrap_seed == 42, "shared transformer bootstrap seed must be 42")
    require(counts.shape == (1000, len(groups)), "shared transformer bootstrap shape mismatch")
    test_mapping = original_artifacts["mappings"]["test"]
    require(
        sorted(test_mapping.student_cluster_id.unique()) == groups.tolist(),
        "Test student groups differ from bootstrap plan",
    )
    codes = pd.Categorical(test_mapping.student_cluster_id, categories=groups).codes
    require((codes >= 0).all(), "unmapped Test student group")

    model = spec["name"]
    prediction = pd.read_csv(
        original_artifacts["seed_dir"].parents[1]
        / "predictions"
        / f"seed_{seed}"
        / f"{model}_seed_{seed}_test.csv"
    )
    y = prediction[[f"true_{label}" for label in LABELS]].to_numpy(dtype=np.int8)
    probabilities = prediction[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    thresholds = (
        prediction[[f"threshold_{label}" for label in LABELS]].iloc[0].to_numpy(dtype=float)
    )
    engine = original.MetricEngine(y, probabilities, thresholds)
    saved_samples = np.load(
        original_artifacts["seed_dir"] / "bootstrap_samples.npy", mmap_mode="r", allow_pickle=False
    )
    keys = [
        tuple(item)
        for item in json.loads(
            (original_artifacts["seed_dir"] / "bootstrap_metric_keys.json").read_text(
                encoding="utf-8"
            )
        )
    ]
    require(saved_samples.shape == (1000, len(keys)), "Original bootstrap samples shape mismatch")
    for replicate in (0, 499, 999):
        values = engine.evaluate(counts[replicate][codes])
        expected = np.asarray([values[key] for key in keys])
        require(
            np.allclose(saved_samples[replicate], expected, rtol=0, atol=1e-12, equal_nan=True),
            "shared bootstrap plan does not reproduce frozen Original samples",
        )
    return (
        codes,
        counts,
        {
            "path": str(path.resolve()),
            "sha256": original.sha256(path),
            "seed": bootstrap_seed,
            "replicates": 1000,
            "student_clusters": len(groups),
            "original_check_draws": [0, 499, 999],
            "original_check_draws_match": True,
        },
    )


def save_predictions(
    path: Path,
    mapping: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    model: str,
    seed: int,
    split: str,
) -> None:
    output = pd.DataFrame(
        {
            "source_index": mapping.source_index,
            "student_cluster_id": mapping.student_cluster_id,
            "condition": "smote",
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "split": split,
        }
    )
    for index, label in enumerate(LABELS):
        output[f"true_{label}"] = labels[:, index]
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"pred_{label}"] = (probabilities[:, index] >= thresholds[index]).astype(np.int8)
        output[f"threshold_{label}"] = thresholds[index]
    original.write_csv(path, output)


def smote_seed_is_complete(output_dir: Path, model: str, seed: int) -> bool:
    seed_dir = output_dir / "artifacts" / f"seed_{seed}"
    marker = seed_dir / "SEED_COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        prediction_dir = output_dir / "predictions" / f"seed_{seed}"
        return (
            value.get("status") == "complete"
            and value.get("model") == model
            and value.get("seed") == seed
            and all((seed_dir / item).exists() for item in value.get("required_files", []))
            and all(
                (prediction_dir / f"{model}_smote_seed_{seed}_{split}.csv").is_file()
                for split in ("validation", "test")
            )
        )
    except (OSError, json.JSONDecodeError):
        return False


def prepare_seed(output_dir: Path, spec: dict[str, str], seed: int) -> tuple[Path, Path, bool]:
    model, display = spec["name"], spec["display"]
    seed_dir = output_dir / "artifacts" / f"seed_{seed}"
    prediction_dir = output_dir / "predictions" / f"seed_{seed}"
    if smote_seed_is_complete(output_dir, model, seed):
        print(f"{display} SMOTE seed {seed} already complete — skipping", flush=True)
        return seed_dir, prediction_dir, True
    if seed_dir.exists() or prediction_dir.exists():
        print(f"{display} SMOTE seed {seed} incomplete — restarting", flush=True)
        shutil.rmtree(seed_dir, ignore_errors=True)
        shutil.rmtree(prediction_dir, ignore_errors=True)
    else:
        print(f"{display} SMOTE seed {seed} not started — starting", flush=True)
    seed_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    return seed_dir, prediction_dir, False


def run_seed(
    spec: dict[str, str],
    original_output: Path,
    output_dir: Path,
    bootstrap_path: Path,
    seed: int,
    jobs: int,
) -> None:
    import torch

    seed_dir, prediction_dir, complete = prepare_seed(output_dir, spec, seed)
    if complete:
        return
    started = time.perf_counter()
    artifacts = validate_original_seed(original_output, spec, seed)
    codes, counts, bootstrap_metadata = validate_bootstrap(bootstrap_path, artifacts, spec, seed)
    labels = artifacts["labels"]
    embeddings = artifacts["embeddings"]
    resampling_start = time.perf_counter()
    resampled = dense_mlsmote(embeddings["train"], labels["train"], seed=seed, jobs=jobs)
    resampling_seconds = time.perf_counter() - resampling_start
    require(
        resampled.summary["initial_minority_labels"] == ["affective_support", "direct_guidance"],
        "initial minority labels differ from the frozen Train-label expectation",
    )
    require(
        resampled.summary["passes"] == RESAMPLING_PASSES
        and resampled.summary["synthetic_rows"] > 0
        and resampled.summary["synthetic_rows"]
        == resampled.summary["resampled_train_rows"] - resampled.summary["original_train_rows"],
        "synthetic-row summary check failed",
    )
    np.save(seed_dir / "synthetic_train_embeddings.npy", resampled.x_synthetic)
    np.save(seed_dir / "synthetic_train_labels.npy", resampled.y_synthetic)
    original.write_csv(seed_dir / "synthetic_provenance.csv", resampled.provenance)
    original.write_csv(seed_dir / "label_imbalance.csv", resampled.imbalance)
    original.write_json(seed_dir / "resampling_summary.json", resampled.summary)
    head_start = time.perf_counter()

    validation_embeddings = np.array(embeddings["validation"], dtype=np.float32, copy=True)
    test_embeddings = np.array(embeddings["test"], dtype=np.float32, copy=True)
    head, head_metadata = original.train_linear_head(
        {"train": resampled.x_resampled, "validation": validation_embeddings},
        {"train": resampled.y_resampled, "validation": labels["validation"]},
        seed,
        seed_dir,
    )
    original_head_path = seed_dir / "original_linear_head.pt"
    smote_head_path = seed_dir / "smote_linear_head.pt"
    original_head_path.replace(smote_head_path)
    head_metadata["checkpoint"] = smote_head_path.name
    head_metadata["checkpoint_sha256"] = original.sha256(smote_head_path)
    validation_probabilities = original.head_probabilities(head, validation_embeddings)
    thresholds = original.select_thresholds(labels["validation"], validation_probabilities)
    test_probabilities = original.head_probabilities(head, test_embeddings)
    head_seconds = time.perf_counter() - head_start
    model = spec["name"]
    save_predictions(
        prediction_dir / f"{model}_smote_seed_{seed}_validation.csv",
        artifacts["mappings"]["validation"],
        labels["validation"],
        validation_probabilities,
        thresholds,
        model,
        seed,
        "validation",
    )
    save_predictions(
        prediction_dir / f"{model}_smote_seed_{seed}_test.csv",
        artifacts["mappings"]["test"],
        labels["test"],
        test_probabilities,
        thresholds,
        model,
        seed,
        "test",
    )
    engine = original.MetricEngine(labels["test"], test_probabilities, thresholds)
    aggregate, per_label = original.metric_rows(engine, model, seed)
    for row in aggregate + per_label:
        row["condition"] = "smote"
    original.write_csv(seed_dir / "run_metrics.csv", pd.DataFrame(aggregate))
    original.write_csv(seed_dir / "label_metrics.csv", pd.DataFrame(per_label))
    threshold_rows = [
        {
            "condition": "smote",
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "label": label,
            "threshold": thresholds[index],
            "selection_split": "validation",
            "selection_rule": THRESHOLD_RULE,
        }
        for index, label in enumerate(LABELS)
    ]
    original.write_csv(seed_dir / "thresholds.csv", pd.DataFrame(threshold_rows))
    bootstrap_rows = original.bootstrap_rows(engine, codes, counts, model, seed, seed_dir)
    for row in bootstrap_rows:
        row["condition"] = "smote"
    original.write_csv(seed_dir / "bootstrap_ci.csv", pd.DataFrame(bootstrap_rows))
    runtime = {
        "condition": "smote",
        "model": model,
        "run_id": f"seed_{seed}",
        "seed": seed,
        "artifact_validation_seconds": resampling_start - started,
        "mlsmote_seconds": resampling_seconds,
        "linear_head_and_evaluation_seconds": head_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    original.write_json(seed_dir / "runtime.json", runtime)
    require(
        file_state(required_original_paths(original_output, model, seed))
        == artifacts["protected_file_state"],
        "a frozen Original artifact changed during the SMOTE run",
    )
    manifest = {
        "condition": "smote",
        "model": model,
        "model_id": spec["model_id"],
        "seed": seed,
        "original_embeddings_reused_without_recomputation": True,
        "original_artifact_hashes": artifacts["artifact_hashes"],
        "original_encoder_checkpoint_hash": artifacts["seed_manifest"]["selected_encoder"][
            "checkpoint_tree_sha256"
        ],
        "embedding_dimension": artifacts["dimension"],
        "pooling_rule": POOLING_RULE,
        "resampling": resampled.summary,
        "head_config": HEAD_CONFIG,
        "linear_head": head_metadata,
        "thresholds": dict(zip(LABELS, thresholds.tolist())),
        "threshold_rule": THRESHOLD_RULE,
        "bootstrap": bootstrap_metadata,
        "validation_test_embeddings_resampled": False,
    }
    original.write_json(seed_dir / "seed_manifest.json", manifest)
    required = [
        "synthetic_train_embeddings.npy",
        "synthetic_train_labels.npy",
        "synthetic_provenance.csv",
        "label_imbalance.csv",
        "resampling_summary.json",
        "smote_linear_head.pt",
        "run_metrics.csv",
        "label_metrics.csv",
        "thresholds.csv",
        "bootstrap_ci.csv",
        "bootstrap_samples.npy",
        "bootstrap_metric_keys.json",
        "runtime.json",
        "seed_manifest.json",
    ]
    original.write_json(
        seed_dir / "SEED_COMPLETE.json",
        {
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "seed": seed,
            "required_files": required,
        },
    )
    del head, resampled
    torch.cuda.empty_cache()
    print(f"{spec['display']} SMOTE seed {seed} complete", flush=True)


def consolidate(
    spec: dict[str, str], original_output: Path, output_dir: Path, bootstrap_path: Path
) -> None:
    model = spec["name"]
    seed_dirs = [output_dir / "artifacts" / f"seed_{seed}" for seed in SEEDS]
    require(
        all(smote_seed_is_complete(output_dir, model, seed) for seed in SEEDS),
        "cannot consolidate until all five SMOTE seeds are complete",
    )
    results = output_dir / "results"
    run = pd.concat(
        [pd.read_csv(path / "run_metrics.csv") for path in seed_dirs], ignore_index=True
    )
    labels = pd.concat(
        [pd.read_csv(path / "label_metrics.csv") for path in seed_dirs], ignore_index=True
    )
    thresholds = pd.concat(
        [pd.read_csv(path / "thresholds.csv") for path in seed_dirs], ignore_index=True
    )
    cis = pd.concat(
        [pd.read_csv(path / "bootstrap_ci.csv") for path in seed_dirs], ignore_index=True
    )
    original.write_csv(results / f"{model}_smote_run_metrics.csv", run)
    original.write_csv(results / f"{model}_smote_label_metrics.csv", labels)
    original.write_csv(results / f"{model}_smote_thresholds.csv", thresholds)
    summary_input = pd.concat(
        [
            run.assign(scope="aggregate", label="all"),
            labels[
                [
                    "condition",
                    "model",
                    "run_id",
                    "seed",
                    "split",
                    "label",
                    "metric",
                    "averaging",
                    "value",
                ]
            ].assign(scope="label"),
        ],
        ignore_index=True,
    )
    summary = (
        summary_input.groupby(
            ["condition", "model", "split", "scope", "label", "metric", "averaging"], dropna=False
        )["value"]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )
    original.write_csv(results / f"{model}_smote_summary_metrics.csv", summary)
    sample_arrays = [np.load(path / "bootstrap_samples.npy") for path in seed_dirs]
    mean_samples = np.mean(np.stack(sample_arrays), axis=0)
    keys = [
        tuple(item)
        for item in json.loads(
            (seed_dirs[0] / "bootstrap_metric_keys.json").read_text(encoding="utf-8")
        )
    ]
    point_map = {
        (row.scope, row.label, row.metric, row.averaging): row["mean"]
        for _, row in summary.iterrows()
    }
    mean_ci = []
    for index, key in enumerate(keys):
        valid = mean_samples[:, index][np.isfinite(mean_samples[:, index])]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        mean_ci.append(
            {
                "condition": "smote",
                "model": model,
                "run_id": "mean_of_runs",
                "seed": np.nan,
                "split": "test",
                "scope": key[0],
                "label": key[1],
                "metric": key[2],
                "averaging": key[3],
                "estimate": point_map[key],
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence": 0.95,
                "bootstrap_unit": "student",
                "method": "percentile",
                "n_replicates": len(mean_samples),
                "n_valid": len(valid),
                "n_invalid": len(mean_samples) - len(valid),
                "estimand": "mean of separate run metrics",
            }
        )
    original.write_csv(
        results / f"{model}_smote_bootstrap_ci.csv",
        pd.concat([cis, pd.DataFrame(mean_ci)], ignore_index=True),
    )
    resampling = []
    imbalance = []
    runtimes = []
    manifests = []
    for seed, path in zip(SEEDS, seed_dirs):
        value = json.loads((path / "resampling_summary.json").read_text(encoding="utf-8"))
        value.update({"condition": "smote", "model": model, "run_id": f"seed_{seed}"})
        resampling.append(value)
        imbalance.append(
            pd.read_csv(path / "label_imbalance.csv").assign(condition="smote", model=model)
        )
        runtimes.append(json.loads((path / "runtime.json").read_text(encoding="utf-8")))
        manifests.append(json.loads((path / "seed_manifest.json").read_text(encoding="utf-8")))
    original.write_csv(results / f"{model}_smote_resampling_summary.csv", pd.DataFrame(resampling))
    original.write_csv(
        results / f"{model}_smote_label_imbalance.csv", pd.concat(imbalance, ignore_index=True)
    )
    original.write_csv(results / f"{model}_smote_runtime.csv", pd.DataFrame(runtimes))
    paired_rows = []
    differences: dict[tuple[str, str], list[np.ndarray]] = {key: [] for key in PAIRED_METRICS}
    paired_points: dict[tuple[str, str], list[tuple[float, float]]] = {
        key: [] for key in PAIRED_METRICS
    }
    for seed, seed_dir, smote_samples in zip(SEEDS, seed_dirs, sample_arrays):
        original_seed = original_output / "artifacts" / f"seed_{seed}"
        original_samples = np.load(original_seed / "bootstrap_samples.npy", allow_pickle=False)
        original_keys = [
            tuple(item)
            for item in json.loads(
                (original_seed / "bootstrap_metric_keys.json").read_text(encoding="utf-8")
            )
        ]
        require(
            keys == original_keys and smote_samples.shape == original_samples.shape,
            "paired bootstrap structure mismatch",
        )
        smote_points = {
            (row.metric, row.averaging): row.value for row in run[run.seed == seed].itertuples()
        }
        original_run = pd.read_csv(original_seed / "run_metrics.csv")
        original_points = {
            (row.metric, row.averaging): row.value for row in original_run.itertuples()
        }
        for metric_key in PAIRED_METRICS:
            key = ("aggregate", "all", *metric_key)
            index = keys.index(key)
            difference = smote_samples[:, index] - original_samples[:, index]
            valid = difference[np.isfinite(difference)]
            lower, upper = np.quantile(valid, [0.025, 0.975])
            smote_point, original_point = float(smote_points[metric_key]), float(
                original_points[metric_key]
            )
            paired_rows.append(
                {
                    "model": model,
                    "run_id": f"seed_{seed}",
                    "seed": seed,
                    "metric": metric_key[0],
                    "averaging": metric_key[1],
                    "original_estimate": original_point,
                    "smote_estimate": smote_point,
                    "difference_smote_minus_original": smote_point - original_point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence": 0.95,
                    "paired_bootstrap_replicates": len(difference),
                    "direction": "negative is favorable"
                    if metric_key[0] == "hamming_loss"
                    else "positive is favorable",
                    "ci_includes_zero": bool(lower <= 0 <= upper),
                    "interpretation": "not clearly separated from zero"
                    if lower <= 0 <= upper
                    else "CI excludes zero",
                }
            )
            differences[metric_key].append(difference)
            paired_points[metric_key].append((smote_point, original_point))
    for metric_key in PAIRED_METRICS:
        difference = np.mean(np.stack(differences[metric_key]), axis=0)
        valid = difference[np.isfinite(difference)]
        lower, upper = np.quantile(valid, [0.025, 0.975])
        smote_point = float(np.mean([item[0] for item in paired_points[metric_key]]))
        original_point = float(np.mean([item[1] for item in paired_points[metric_key]]))
        paired_rows.append(
            {
                "model": model,
                "run_id": "mean_of_runs",
                "seed": np.nan,
                "metric": metric_key[0],
                "averaging": metric_key[1],
                "original_estimate": original_point,
                "smote_estimate": smote_point,
                "difference_smote_minus_original": smote_point - original_point,
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence": 0.95,
                "paired_bootstrap_replicates": len(difference),
                "direction": "negative is favorable"
                if metric_key[0] == "hamming_loss"
                else "positive is favorable",
                "ci_includes_zero": bool(lower <= 0 <= upper),
                "interpretation": "not clearly separated from zero"
                if lower <= 0 <= upper
                else "CI excludes zero",
            }
        )
    paired = pd.DataFrame(paired_rows)
    original.write_csv(results / f"{model}_smote_paired_vs_original.csv", paired)
    original.write_json(
        results / f"{model}_smote_model_configs.json",
        {
            "protocol_version": "frozen_contextual_embedding_mlsmote",
            "condition": "smote",
            "model": model,
            "model_id": spec["model_id"],
            "seeds": SEEDS,
            "original_embeddings_reused_without_recomputation": True,
            "mlsmote": {
                "k_neighbors": 5,
                "passes": RESAMPLING_PASSES,
                "distance": "Euclidean",
                "minority_definition": "IRLbl > current MeanIR (recomputed each pass)",
                "resampling_rule": (
                    f"{RESAMPLING_PASSES} iterative passes; recompute IRLbl > MeanIR after each pass; "
                    "one synthetic row per original occurrence in each active minority bag"
                ),
                "feature_rule": "seed + gap * (neighbor - seed), 0 < gap < 1",
                "label_rule": "strict majority over seed plus five neighbors; at least 4 of 6",
                "float32_uniqueness_safeguard": "retry strict-gap draws for the same uniformly selected neighbor on an exact stored-row collision",
            },
            "downstream_head": HEAD_CONFIG,
            "threshold_selection": THRESHOLD_RULE,
            "bootstrap_plan_sha256": original.sha256(bootstrap_path),
            "seed_manifests": manifests,
        },
    )
    original.write_json(
        results / f"{model}_smote_validation_checks.json",
        {
            "status": "passed",
            "original_model": model,
            "original_seeds_complete": SEEDS,
            "original_embeddings_reused_without_recomputation": True,
            "train_validation_test_expected_rows": EXPECTED_ROWS,
            "passes": RESAMPLING_PASSES,
            "initial_minority_labels": resampling[0]["initial_minority_labels"],
            "minority_labels_by_seed": {
                item["run_id"]: item["minority_labels"] for item in resampling
            },
            "synthetic_rows_by_seed": {
                item["run_id"]: item["synthetic_rows"] for item in resampling
            },
            "validation_test_embeddings_untouched": True,
            "all_synthetic_labels_binary": True,
            "all_synthetic_embeddings_finite": True,
            "all_synthetic_rows_genuine_interpolations": True,
            "shared_bootstrap_path": str(bootstrap_path.resolve()),
            "shared_bootstrap_sha256": original.sha256(bootstrap_path),
            "paired_seed_and_draw_alignment": True,
            "original_head_config_exact_match": True,
        },
    )
    original.write_json(
        output_dir / f"{model.upper()}_SMOTE_COMPLETE.json",
        {
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "model_id": spec["model_id"],
            "seeds": SEEDS,
            "results_directory": str(results),
        },
    )


def parser_for(spec: dict[str, str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Train the classifier with MLSMOTE on frozen {spec['display']} embeddings."
    )
    parser.add_argument("--original-output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-plan", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    return parser


def main(spec: dict[str, str]) -> None:
    args = parser_for(spec).parse_args()
    for name in ("original_output", "output_dir", "bootstrap_plan"):
        require(getattr(args, name) is not None, f"--{name.replace('_', '-')} is required")
    require(1 <= args.jobs <= 8, "--jobs must be between 1 and 8")
    original_output = args.original_output.resolve()
    output_dir = args.output_dir.resolve()
    bootstrap_path = args.bootstrap_plan.resolve()
    require(original_output != output_dir, "SMOTE output must differ from Original output")
    require(
        not output_dir.is_relative_to(Path(__file__).resolve().parents[1]),
        "Set the output directory outside the source tree.",
    )
    validate_model_original(original_output, spec)
    first = validate_original_seed(original_output, spec, SEEDS[0])
    validate_bootstrap(bootstrap_path, first, spec, SEEDS[0])
    import torch

    require(
        torch.cuda.is_available(),
        "CUDA is required for linear-head training; refusing CPU training",
    )
    for child in ("results", "predictions", "artifacts", "logs"):
        (output_dir / child).mkdir(parents=True, exist_ok=True)
    overall_marker = output_dir / f"{spec['name'].upper()}_SMOTE_COMPLETE.json"
    all_seeds_complete = all(
        smote_seed_is_complete(output_dir, spec["name"], seed) for seed in SEEDS
    )
    if overall_marker.exists() and all_seeds_complete:
        marker = json.loads(overall_marker.read_text(encoding="utf-8"))
        if marker.get("status") == "complete" and marker.get("model") == spec["name"]:
            print(
                f"{spec['display']} SMOTE already complete — no scientific outputs changed",
                flush=True,
            )
            return
    if overall_marker.exists():
        overall_marker.unlink()
    for seed in SEEDS:
        run_seed(spec, original_output, output_dir, bootstrap_path, seed, args.jobs)
    consolidate(spec, original_output, output_dir, bootstrap_path)
    print(f"{spec['display']} SMOTE complete: {output_dir}", flush=True)
