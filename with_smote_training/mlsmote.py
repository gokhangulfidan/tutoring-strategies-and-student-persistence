from __future__ import annotations

import hashlib
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def model_directory() -> Path:
    root = Path(__file__).resolve().parents[1]
    files = ("run_classical_models.py", "common_transformer.py", "llama32_3b.py")
    default = root / "model_training"
    if all((default / name).is_file() for name in files):
        return default
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and all((path / name).is_file() for name in files)
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Keep the original training scripts together in a sibling directory."
        )
    return candidates[0]


@dataclass
class MLSMOTEResult:
    x_resampled: sp.csr_matrix
    y_resampled: np.ndarray
    x_synthetic: sp.csr_matrix
    y_synthetic: np.ndarray
    provenance: pd.DataFrame
    imbalance: pd.DataFrame
    combination_counts: pd.DataFrame
    summary: dict[str, object]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def imbalance_statistics(
    y: np.ndarray, label_names: list[str]
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    y = np.asarray(y)
    require(y.ndim == 2 and y.shape[1] == len(label_names), "Unexpected label matrix shape.")
    require(np.isin(y, [0, 1]).all(), "Labels must be binary.")
    counts = y.sum(axis=0).astype(int)
    require((counts > 0).all(), "Every label must have at least one positive instance.")
    irlbl = counts.max() / counts
    mean_ir = float(irlbl.mean())
    minority = irlbl > mean_ir
    return counts, irlbl, mean_ir, minority


def _combination_table(
    y: np.ndarray, stage: str, seed: int, original_combinations: set[str]
) -> pd.DataFrame:
    combinations = pd.Series(["".join(map(str, row.astype(int))) for row in y])
    counts = combinations.value_counts().sort_index()
    return pd.DataFrame(
        {
            "seed": seed,
            "stage": stage,
            "label_combination": counts.index,
            "count": counts.to_numpy(),
            "novel_vs_original_train": [item not in original_combinations for item in counts.index],
        }
    )


def _row_hash(row: sp.csr_matrix) -> str:
    row = row.tocsr(copy=True)
    row.sort_indices()
    row.eliminate_zeros()
    digest = hashlib.sha256()
    digest.update(np.asarray(row.indices, dtype=np.int64).tobytes())
    digest.update(np.asarray(row.data, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _strict_gap(rng: np.random.Generator) -> float:
    epsilon = np.finfo(np.float64).eps
    return float(epsilon + (1.0 - 2.0 * epsilon) * rng.random())


def _unique_interpolation(
    seed_row: sp.csr_matrix,
    reference_row: sp.csr_matrix,
    rng: np.random.Generator,
    forbidden_hashes: set[str],
    max_attempts: int = 256,
) -> tuple[sp.csr_matrix, float, str, int]:
    diff = reference_row - seed_row
    for attempt in range(1, max_attempts + 1):
        gap = _strict_gap(rng)
        candidate = (seed_row + diff.multiply(gap)).astype(np.float32).tocsr()
        candidate.eliminate_zeros()
        candidate_hash = _row_hash(candidate)
        if (
            (candidate != seed_row).nnz > 0
            and (candidate != reference_row).nnz > 0
            and candidate_hash not in forbidden_hashes
        ):
            return candidate, gap, candidate_hash, attempt
    raise ValueError(
        "Failed to generate a unique genuine interpolation after 256 strict-gap draws."
    )


def _nearest_distinct_neighbors(
    bag_matrix: sp.csr_matrix,
    bag_global_indices: np.ndarray,
    k_neighbors: int,
    jobs: int,
) -> list[np.ndarray]:
    require(
        len(bag_global_indices) > k_neighbors, "Minority-label bag is too small for requested k."
    )
    search = NearestNeighbors(metric="euclidean", algorithm="brute", n_jobs=jobs)
    search.fit(bag_matrix)
    distances, local_indices = search.kneighbors(bag_matrix, n_neighbors=len(bag_global_indices))
    result: list[np.ndarray] = []
    for local_seed in range(len(bag_global_indices)):
        candidates = []
        for distance, local_neighbor in zip(distances[local_seed], local_indices[local_seed]):
            local_neighbor = int(local_neighbor)
            if local_neighbor == local_seed or float(distance) <= 0.0:
                continue
            candidates.append((float(distance), int(bag_global_indices[local_neighbor])))
        candidates.sort(key=lambda item: (item[0], item[1]))
        require(
            len(candidates) >= k_neighbors,
            "Fewer than k distinct positive-distance neighbors in a minority-label bag.",
        )
        result.append(np.asarray([item[1] for item in candidates[:k_neighbors]], dtype=int))
    return result


def mlsmote_resample(
    x_train: sp.csr_matrix,
    y_train: np.ndarray,
    label_names: list[str],
    seed: int,
    k_neighbors: int = 5,
    jobs: int = 1,
    passes: int = 3,
) -> MLSMOTEResult:
    require(sp.isspmatrix_csr(x_train), "MLSMOTE requires a sparse CSR training matrix.")
    require(x_train.shape[0] == len(y_train), "Feature/label row mismatch.")
    require(k_neighbors == 5, "Final benchmark fixes k_neighbors=5.")
    require(passes >= 1, "MLSMOTE requires at least one pass.")
    require(x_train.dtype == np.float32, "Final benchmark requires float32 TF-IDF.")
    require(
        x_train.data.size == 0 or float(x_train.data.min()) >= 0.0,
        "Original features must be non-negative.",
    )
    y_train = np.asarray(y_train, dtype=np.int8)
    counts_before, ir_before, mean_ir_before, minority = imbalance_statistics(y_train, label_names)
    original_combinations = {"".join(map(str, row.astype(int))) for row in y_train}
    original_hashes = {_row_hash(x_train[index]) for index in range(x_train.shape[0])}
    forbidden_hashes = set(original_hashes)
    rng = np.random.default_rng(seed)

    synthetic_rows: list[sp.csr_matrix] = []
    synthetic_labels: list[np.ndarray] = []
    provenance_rows: list[dict[str, object]] = []
    y_current = y_train
    selected_ever = np.zeros(len(label_names), dtype=bool)
    bag_indices_cache: dict[int, np.ndarray] = {}
    neighbor_cache: dict[int, list[np.ndarray]] = {}
    active_labels_by_pass: list[dict[str, object]] = []
    collision_retries = 0
    for pass_index in range(1, passes + 1):
        _, _, pass_mean_ir, pass_minority = imbalance_statistics(y_current, label_names)
        pass_active_labels = [label_names[index] for index in np.flatnonzero(pass_minority)]
        pass_new_labels: list[np.ndarray] = []
        for label_index, label_name in enumerate(label_names):
            if not pass_minority[label_index]:
                continue
            selected_ever[label_index] = True
            if label_index not in bag_indices_cache:
                bag_indices = np.flatnonzero(y_train[:, label_index] == 1)
                bag_matrix = x_train[bag_indices].tocsr()
                bag_indices_cache[label_index] = bag_indices
                neighbor_cache[label_index] = _nearest_distinct_neighbors(
                    bag_matrix, bag_indices, k_neighbors, jobs
                )
            bag_indices = bag_indices_cache[label_index]
            neighbor_sets = neighbor_cache[label_index]
            for local_seed, global_seed in enumerate(bag_indices):
                neighbors = neighbor_sets[local_seed]
                reference_position = int(rng.integers(0, k_neighbors))
                global_reference = int(neighbors[reference_position])
                seed_row = x_train[int(global_seed)]
                reference_row = x_train[global_reference]
                synthetic, gap, synthetic_hash, attempts = _unique_interpolation(
                    seed_row, reference_row, rng, forbidden_hashes
                )
                forbidden_hashes.add(synthetic_hash)
                collision_retries += attempts - 1
                neighborhood_labels = np.vstack([y_train[int(global_seed)], y_train[neighbors]])

                synthetic_label = (
                    neighborhood_labels.sum(axis=0) > ((k_neighbors + 1) / 2.0)
                ).astype(np.int8)
                require(
                    synthetic_label[label_index] == 1,
                    "Synthetic row lost its processed minority label.",
                )
                synthetic_rows.append(synthetic)
                synthetic_labels.append(synthetic_label)
                pass_new_labels.append(synthetic_label)
                provenance_rows.append(
                    {
                        "synthetic_index": len(synthetic_rows) - 1,
                        "mlsmote_seed": seed,
                        "pass_index": pass_index,
                        "minority_label": label_name,
                        "seed_train_row_position": int(global_seed),
                        "reference_train_row_position": global_reference,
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
            y_current = np.vstack([y_current, np.vstack(pass_new_labels).astype(np.int8)])
        else:
            break

    require(synthetic_rows, "No minority labels met IRLbl > MeanIR.")
    x_synthetic = sp.vstack(synthetic_rows, format="csr", dtype=np.float32)
    y_synthetic = np.vstack(synthetic_labels).astype(np.int8)
    require(
        y_synthetic.shape == (x_synthetic.shape[0], len(label_names)),
        "Unexpected synthetic label shape.",
    )
    require(np.isin(y_synthetic, [0, 1]).all(), "Synthetic labels are not binary.")
    minimum_synthetic_value = float(x_synthetic.data.min()) if x_synthetic.nnz else 0.0
    require(
        minimum_synthetic_value >= 0.0,
        "Negative synthetic feature value; refusing to fit MultinomialNB.",
    )

    synthetic_hashes = [_row_hash(x_synthetic[index]) for index in range(x_synthetic.shape[0])]
    matches_original = sum(item in original_hashes for item in synthetic_hashes)
    duplicate_synthetic = len(synthetic_hashes) - len(set(synthetic_hashes))
    require(
        matches_original == 0,
        "At least one synthetic feature row duplicated an original Train row.",
    )
    require(duplicate_synthetic == 0, "Duplicate synthetic feature rows were generated.")

    x_resampled = sp.vstack([x_train, x_synthetic], format="csr", dtype=np.float32)
    y_resampled = np.vstack([y_train, y_synthetic]).astype(np.int8)
    counts_after, ir_after, mean_ir_after, minority_after = imbalance_statistics(
        y_resampled, label_names
    )
    before_cardinality = float(y_train.sum(axis=1).mean())
    after_cardinality = float(y_resampled.sum(axis=1).mean())

    imbalance_rows = []
    for stage, counts, irlbl, mean_ir, status in (
        ("before", counts_before, ir_before, mean_ir_before, minority),
        ("after", counts_after, ir_after, mean_ir_after, minority_after),
    ):
        for index, label_name in enumerate(label_names):
            imbalance_rows.append(
                {
                    "seed": seed,
                    "stage": stage,
                    "label": label_name,
                    "positive_count": int(counts[index]),
                    "max_positive_count": int(counts.max()),
                    "irlbl": float(irlbl[index]),
                    "mean_ir": mean_ir,
                    "minority_irlbl_gt_meanir": bool(status[index]),
                    "selected_for_resampling": bool(selected_ever[index]),
                }
            )
    combination_counts = pd.concat(
        [
            _combination_table(y_train, "original_train", seed, original_combinations),
            _combination_table(y_synthetic, "synthetic_only", seed, original_combinations),
            _combination_table(y_resampled, "resampled_train", seed, original_combinations),
        ],
        ignore_index=True,
    )
    synthetic_combinations = {"".join(map(str, row.astype(int))) for row in y_synthetic}
    novel_combinations = sorted(synthetic_combinations - original_combinations)
    summary = {
        "seed": seed,
        "k_neighbors": k_neighbors,
        "passes": passes,
        "distance": "Euclidean in original-Train-fitted sparse TF-IDF space",
        "minority_definition": "IRLbl > current MeanIR (recomputed each pass)",
        "initial_minority_labels": [label_names[index] for index in np.flatnonzero(minority)],
        "minority_labels": [label_names[index] for index in np.flatnonzero(selected_ever)],
        "minority_labels_by_pass": active_labels_by_pass,
        "resampling_rule": (
            f"{passes} iterative passes; recompute IRLbl > MeanIR after each pass; "
            "one synthetic instance per original seed in each active minority-label bag"
        ),
        "label_rule": "strict majority/ranking over seed plus five neighbors; at least 4 of 6",
        "original_train_rows": int(x_train.shape[0]),
        "synthetic_rows": int(x_synthetic.shape[0]),
        "resampled_train_rows": int(x_resampled.shape[0]),
        "minimum_synthetic_feature_value": minimum_synthetic_value,
        "maximum_synthetic_feature_value": float(x_synthetic.data.max())
        if x_synthetic.nnz
        else 0.0,
        "synthetic_rows_matching_original": matches_original,
        "duplicate_synthetic_rows": duplicate_synthetic,
        "unique_interpolation_retry_count": collision_retries,
        "unique_interpolation_max_attempts": 256,
        "original_unique_label_combinations": len(original_combinations),
        "synthetic_unique_label_combinations": len(synthetic_combinations),
        "resampled_unique_label_combinations": len(
            {"".join(map(str, row.astype(int))) for row in y_resampled}
        ),
        "novel_synthetic_label_combinations": novel_combinations,
        "novel_synthetic_label_combination_count": len(novel_combinations),
        "cardinality_before": before_cardinality,
        "cardinality_after": after_cardinality,
        "density_before": before_cardinality / len(label_names),
        "density_after": after_cardinality / len(label_names),
        "complete_training_matrix_densified": False,
    }
    return MLSMOTEResult(
        x_resampled=x_resampled,
        y_resampled=y_resampled,
        x_synthetic=x_synthetic,
        y_synthetic=y_synthetic,
        provenance=pd.DataFrame(provenance_rows),
        imbalance=pd.DataFrame(imbalance_rows),
        combination_counts=combination_counts,
        summary=summary,
    )
